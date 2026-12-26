#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gpuq — 多会话共用的 GPU 排队器（单写者 + 任务队列 + 打断自愈）

为什么要它
    同一台 ComfyUI 被多个会话/脚本直接 POST /prompt，会出三种事故：
      1. 抢显存/抢模型：Qwen 和 H3 来回换，每次都要卸载-重载，还容易 OOM；
      2. 互相打断：任何客户端调一次 /interrupt，正在跑的别人的任务就废了；
      3. 谁都不知道卡在干嘛：队列里的东西没有任何归属和记录。
    解法只有一个：**每台卡只允许一个写者（worker）**，所有会话把任务丢进队列，
    由 worker 串行提交。客户端不再直连 ComfyUI，也不许调 /interrupt。

用法
    python3 gpuq.py hosts
    python3 gpuq.py submit --host gpu-a --workflow wf.json --out ./out --name 镜05
    python3 gpuq.py run    --host gpu-a --workflow wf.json --out ./out --name 镜05   # 提交并等结果
    python3 gpuq.py worker --host gpu-a --daemon      # 后台常驻（有活干活，空闲 30 分钟自退）
    python3 gpuq.py status [--host gpu-a]
    python3 gpuq.py wait <job_id> --timeout 1800
    python3 gpuq.py cancel <job_id>
    python3 gpuq.py doctor

约定
    - 每台卡同一时刻只有一个 worker（fcntl 独占锁），第二个启动会直接退出；
    - 队列按「同模型优先」排序，减少模型换进换出（这是"抢模型"的真正成本）；
    - 被外部打断（execution_interrupted）自动重排，最多 3 次，并记账；
    - worker 永不调用 /interrupt，永不删除别人队列里的任务。
"""

import argparse
import contextlib
import fcntl
import hmac
import ipaddress
import json
import os
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.abspath(os.environ.get("GPUQ_ROOT") or os.path.expanduser("~/.gpuq"))
HOSTS_FILE = os.path.join(ROOT, "hosts.json")
NODE_STATES_FILE = os.path.join(ROOT, "node_states.json")
NODE_STATES_LOCK = os.path.join(ROOT, "node_states.lock")
API_TOKEN_FILE = os.path.join(ROOT, "api_token")
VALID_NODE_STATES = ("active", "draining", "paused")
BATCH_GAP_GRACE_SEC = 20
DEFAULT_API_PORT = 8078
DEFAULT_HOSTS = {
    "gpu-local": {
        "url": "http://127.0.0.1:8188",
        "tunnel": None,
        "note": "Local ComfyUI instance (customize in ~/.gpuq/hosts.json)",
    },
}
MAX_ATTEMPTS = 3
PAUSED_REMIND_SEC = int(os.environ.get("GPUQ_PAUSED_REMIND_SEC", str(4 * 3600)))
RECONCILE_INTERVAL_SEC = int(os.environ.get("GPUQ_RECONCILE_SEC", "30"))
WXPUSHER_ENV = os.environ.get("GPUQ_WXPUSHER_ENV", os.path.join(ROOT, "wxpusher.env"))
PUSH_LOG_FILE = os.environ.get("GPUQ_PUSH_LOG", os.path.join(ROOT, "push.log"))
_conflict_state = {"hits": 0, "alerted": False}
_conflict_lock = threading.Lock()


# ---------------------------------------------------------------- 基础设施

def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(host, msg):
    line = "[%s] %s" % (now(), msg)
    print(line, flush=True)
    with open(os.path.join(ROOT, host, "worker.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def hosts():
    if os.path.exists(HOSTS_FILE):
        return json.load(open(HOSTS_FILE, encoding="utf-8"))
    os.makedirs(ROOT, exist_ok=True)
    json.dump(DEFAULT_HOSTS, open(HOSTS_FILE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return DEFAULT_HOSTS


def hdir(host, *parts):
    p = os.path.join(ROOT, host, *parts)
    os.makedirs(p if parts else os.path.dirname(p), exist_ok=True)
    return p


def dirs(host):
    for d in ("pending", "running", "done", "failed", "cancelled", "abandoned"):
        os.makedirs(os.path.join(ROOT, host, d), exist_ok=True)


# ---------------------------------------------------------------- 节点状态机与队列头部重排

@contextlib.contextmanager
def _node_states_lock():
    os.makedirs(ROOT, exist_ok=True)
    with open(NODE_STATES_LOCK, "a+", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield f
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def _atomic_write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp." + str(os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_node_states():
    """读取持久化节点状态，缺失主机补默认 active。"""
    hosts_cfg = hosts()
    with _node_states_lock():
        raw = {}
        if os.path.exists(NODE_STATES_FILE):
            try:
                with open(NODE_STATES_FILE, encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    raw = loaded
            except (OSError, ValueError):
                raw = {}
        out = {}
        for h in hosts_cfg:
            entry = raw.get(h) if isinstance(raw.get(h), dict) else {}
            st = entry.get("state", "active")
            if st not in VALID_NODE_STATES:
                st = "active"
            out[h] = {
                "state": st,
                "updated_at": str(entry.get("updated_at") or ""),
                "reason": str(entry.get("reason") or ""),
                "paused_reminded_at": str(entry.get("paused_reminded_at") or ""),
            }
        return out


def get_node_state(host):
    return read_node_states().get(host, {}).get("state", "active")


def worker_alive(host):
    """检查该卡是否已有独占 worker 在跑。"""
    lock_path = os.path.join(ROOT, host, "worker.lock")
    if not os.path.exists(lock_path):
        return False
    with open(lock_path, "a+") as f:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            return False
        except OSError:
            return True


# ---------------------------------------------------------------- 幂等索引

IDEM_STATES_ACTIVE = ("pending", "running", "done")
IDEM_STATES_RETRY = ("failed", "abandoned", "cancelled")


def _host_dir(host):
    p = os.path.join(ROOT, host)
    os.makedirs(p, exist_ok=True)
    return p


@contextlib.contextmanager
def submit_lock(host):
    """host 级独占锁：submit / cancel 的读改写都在同一把锁下完成。"""
    path = os.path.join(_host_dir(host), "submit.lock")
    with open(path, "a+") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield f
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def idem_conn(host):
    path = os.path.join(_host_dir(host), "idem_index.db")
    c = sqlite3.connect(path, timeout=10.0, isolation_level=None)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA busy_timeout=10000")
    c.execute(
        """CREATE TABLE IF NOT EXISTS idem(
               exec_idem_key TEXT PRIMARY KEY,
               jid TEXT,
               task_id TEXT,
               state TEXT,
               created_at TEXT)"""
    )
    return c


def idem_lookup(host, key):
    if not key:
        return None
    c = idem_conn(host)
    try:
        return c.execute("SELECT * FROM idem WHERE exec_idem_key=?", (key,)).fetchone()
    finally:
        c.close()


def set_idem_state(host, key, state, jid=None):
    """状态流转时同步幂等索引；索引不存在则静默跳过（兼容手工提交）。"""
    if not key:
        return
    c = idem_conn(host)
    try:
        if jid:
            c.execute("UPDATE idem SET state=?, jid=? WHERE exec_idem_key=?", (state, jid, key))
        else:
            c.execute("UPDATE idem SET state=? WHERE exec_idem_key=?", (state, key))
    finally:
        c.close()


def _job_path(host, state, jid):
    return os.path.join(ROOT, host, state, jid + ".json")


def job_state(host, jid):
    for state in ("running", "pending", "done", "failed", "cancelled", "abandoned"):
        if os.path.exists(_job_path(host, state, jid)):
            return state
    return None


def http(url, path, data=None, timeout=30):
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(url + path, data=body,
                                 method="POST" if body is not None else "GET")
    if body is not None:
        req.add_header("Content-Type", "application/json")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as r:
        return r.read()


def get_json(host, path, timeout=30):
    raw = http(hosts()[host]["url"], path, timeout=timeout)
    return json.loads(raw or b"{}")


# ---------------------------------------------------------------- 隧道

def local_port_open(port, timeout=1.0):
    try:
        with socket.create_connection(("127.0.0.1", int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def comfy_ready_for_submit(host):
    """2026-12-03 手动模式：只探测 ComfyUI 是否已由人手动启动，绝不自作主张切引擎。

    返回 (ready, detail)。没启动就退回 pending 等，日志给出操作提示；
    不再自动强切引擎（ComfyUI 由运维侧控制启动）。
    """
    try:
        get_json(host, "/system_stats", timeout=5)
        return True, "ComfyUI 已在线"
    except Exception as e:               # noqa: BLE001
        cfg = hosts()[host]
        if cfg.get("engine_url"):
            panel = cfg.get("control_panel_url") or cfg["engine_url"]
            return False, (f"ComfyUI 未启动（手动模式）：请先在控制面板 ({panel}) 切换节点 {host} 到生图模式")
        return False, "ComfyUI 不可达：%s: %s" % (type(e).__name__, e)


def ensure_tunnel(host):
    """保证本机转发端口存在。只看 TCP 端口，不看 ComfyUI 健康——
    chat 模式下 ComfyUI 本来就是停的，隧道仍然应该保留。"""
    cfg = hosts()[host]
    tun = cfg.get("tunnel")
    if not tun:
        return
    if local_port_open(tun["local"]):
        return  # Reuse a working tunnel even if another session owns it.
    pidfile = os.path.join(ROOT, host, "tunnel.pid")
    if os.path.exists(pidfile):
        try:
            pid = int(open(pidfile).read().strip())
            os.kill(pid, 0)
            raise RuntimeError("隧道进程在但本地端口不通；未杀进程、未重复拉隧道")
        except (ValueError, ProcessLookupError, PermissionError):
            with contextlib.suppress(OSError):
                os.remove(pidfile)
    os.makedirs(os.path.join(ROOT, host), exist_ok=True)
    p = subprocess.Popen(
        ["ssh", "-N", "-o", "ExitOnForwardFailure=yes", "-o", "BatchMode=yes",
         "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
         "-L", "%d:127.0.0.1:%d" % (tun["local"], tun["remote"]), tun["ssh"]],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    open(pidfile, "w").write(str(p.pid))
    for _ in range(40):
        if local_port_open(tun["local"]):
            return
        time.sleep(0.5)
    raise RuntimeError("隧道起不来：%s" % cfg["url"])


# ---------------------------------------------------------------- 提交

def submit(args):
    hosts_cfg = hosts()
    if args.host not in hosts_cfg:
        sys.exit("没有这台卡：%s（可用：%s）" % (args.host, ", ".join(hosts_cfg)))
    wf = json.load(open(args.workflow, encoding="utf-8"))
    wf = {k: v for k, v in wf.items() if isinstance(v, dict) and "class_type" in v}
    dirs(args.host)
    idem_key = getattr(args, "idem_key", "") or ""
    task_id = getattr(args, "task_id", "") or ""

    with submit_lock(args.host):
        if idem_key:
            row = idem_lookup(args.host, idem_key)
            if row and row["state"] in IDEM_STATES_ACTIVE:
                print(row["jid"])
                return row["jid"]

        jid = "%s_%s" % (time.strftime("%m%d-%H%M%S"), uuid.uuid4().hex[:6])
        job = {
            "id": jid,
            "host": args.host,
            "workflow": wf,
            "out": os.path.abspath(args.out),
            "name": args.name or jid,
            "model_key": args.model_key or guess_model(wf),
            "priority": args.priority,
            "timeout_s": args.timeout,
            "attempts": 0,
            "by": args.by or os.environ.get("GPUQ_USER", "unknown"),
            "created_at": now(),
            "link_only": bool(getattr(args, "link_only", False)),
            "task_id": task_id,
            "idem_key": idem_key,
        }
        path = os.path.join(ROOT, args.host, "pending", jid + ".json")
        tmp = path + ".tmp"
        json.dump(job, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
        os.replace(tmp, path)
        if idem_key:
            c = idem_conn(args.host)
            try:
                c.execute(
                    "INSERT OR REPLACE INTO idem(exec_idem_key,jid,task_id,state,created_at) "
                    "VALUES(?,?,?,?,?)",
                    (idem_key, jid, task_id, "pending", now()),
                )
            finally:
                c.close()
    if not os.environ.get("GPUQ_NO_WORKER") and get_node_state(args.host) == "active":
        ensure_worker(args.host)
    print(jid)
    return jid


def guess_model(wf):
    for n in wf.values():
        if n["class_type"] in ("UNETLoader",):
            return os.path.splitext(n["inputs"].get("unet_name", "?"))[0]
    return "?"


def ensure_worker(host):
    if worker_alive(host):
        return                   # 已有 worker 在跑
    here = os.path.abspath(__file__)
    subprocess.Popen([sys.executable, here, "worker", "--host", host, "--idle-exit", "1800"],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


# ---------------------------------------------------------------- worker

def _sort_pending_jobs(jobs, last_model):
    # 排序：①立即退出放回的任务绝对优先（requeue_head）②与上一个任务同模型优先 ③priority 大优先 ④先来先做
    jobs.sort(key=lambda t: (
        0 if t[1].get("requeue_head") else 1,
        -(1 if last_model and t[1].get("model_key") == last_model else 0),
        -t[1].get("priority", 0),
        t[1].get("requeued_epoch", 0.0),
        t[1]["id"],
    ))


def pick_next(host, last_model):
    files = [os.path.join(ROOT, host, "pending", f) for f in os.listdir(os.path.join(ROOT, host, "pending"))]
    jobs = []
    for p in files:
        if not p.endswith(".json"):
            continue
        try:
            jobs.append((p, json.load(open(p, encoding="utf-8"))))
        except Exception:                # noqa: BLE001
            continue
    if not jobs:
        return None, None
    _sort_pending_jobs(jobs, last_model)
    return jobs[0]


def run_worker(host, idle_exit):
    dirs(host)
    lock_path = os.path.join(ROOT, host, "worker.lock")
    lf = open(lock_path, "a+")
    try:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lf.close()
        print("已有 worker 在跑这台卡，本次退出（单写者原则）")
        return 0
    try:
        log(host, "worker 启动 pid=%d" % os.getpid())
        ensure_tunnel(host)
        last_activity = time.time()
        last_model = None
        while True:
            active = sorted(p for p in os.listdir(os.path.join(ROOT, host, "running")) if p.endswith(".json"))
            if active:
                path = os.path.join(ROOT, host, "running", active[0])
                with open(path, encoding="utf-8") as f:
                    job = json.load(f)
            else:
                if get_node_state(host) != "active":
                    if time.time() - last_activity > idle_exit:
                        log(host, "节点处于 %s 且空闲 %ds，worker 退出" % (get_node_state(host), idle_exit))
                        return 0
                    time.sleep(2)
                    continue
                path, job = pick_next(host, last_model)
            if job is None or path is None:
                if time.time() - last_activity > idle_exit:
                    log(host, "空闲 %ds，worker 退出" % idle_exit)
                    return 0
                time.sleep(3)
                continue
            last_activity = time.time()
            os.replace(path, os.path.join(ROOT, host, "running", job["id"] + ".json"))
            set_idem_state(host, job.get("idem_key"), "running", job["id"])
            ok = do_job(host, job)
            last_model = job.get("model_key")
            if ok == "requeued":
                _move_running_to_pending_head(host, job, reason=job.get("requeue_reason", "stop_now"))
                log(host, "%s 已被立即退出中断，放回队列头部" % job["id"])
                last_activity = time.time()
                continue
            if ok == "deferred":
                # 引擎没切过去（如游戏模式/看板重启），任务没提交，安全退回 pending
                src = os.path.join(ROOT, host, "running", job["id"] + ".json")
                dst = os.path.join(ROOT, host, "pending", job["id"] + ".json")
                with contextlib.suppress(OSError):
                    os.replace(src, dst)
                set_idem_state(host, job.get("idem_key"), "pending", job["id"])
                log(host, "%s 引擎未就绪，退回 pending，30s 后重试" % job["id"])
                time.sleep(30)
                last_activity = time.time()
                continue
            if ok is None:
                log(host, "%s 待核对：%s（保留running，不自动重排）" % (job["id"], job.get("error")))
                return 2
            if ok == "cancelled":
                job["cancelled_at"] = now()
                save_running(host, job)
                os.replace(os.path.join(ROOT, host, "running", job["id"] + ".json"),
                           os.path.join(ROOT, host, "cancelled", job["id"] + ".json"))
                set_idem_state(host, job.get("idem_key"), "cancelled", jid=job["id"])
                log(host, "%s 已取消（未下载产物、未写 out）" % job["id"])
                last_activity = time.time()
                continue
            if ok:
                for k in ("requeue_head", "requeued_at", "requeued_epoch", "requeue_reason"):
                    job.pop(k, None)
                save_running(host, job)
                os.replace(os.path.join(ROOT, host, "running", job["id"] + ".json"),
                           os.path.join(ROOT, host, "done", job["id"] + ".json"))
                set_idem_state(host, job.get("idem_key"), "done", job["id"])
            else:
                job["attempts"] += 1
                if job.get("retryable") and job["attempts"] < MAX_ATTEMPTS:
                    job.pop("prompt_id", None)
                    job.pop("submitted_at", None)
                    job.pop("submitted_epoch", None)
                    job.pop("submission_uncertain", None)
                    job["last_error"] = job.get("error")
                    p = os.path.join(ROOT, host, "pending", job["id"] + ".json")
                    json.dump(job, open(p + ".tmp", "w", encoding="utf-8"), ensure_ascii=False)
                    os.replace(p + ".tmp", p)
                    with contextlib.suppress(OSError):
                        os.remove(os.path.join(ROOT, host, "running", job["id"] + ".json"))
                    set_idem_state(host, job.get("idem_key"), "pending", job["id"])
                    log(host, "%s 失败（%s），已重排 第%d次" % (job["id"], str(job.get("error"))[:120], job["attempts"]))
                    time.sleep(5)
                else:
                    save_running(host, job)
                    os.replace(os.path.join(ROOT, host, "running", job["id"] + ".json"),
                               os.path.join(ROOT, host, "failed", job["id"] + ".json"))
                    set_idem_state(host, job.get("idem_key"), "failed", job["id"])
                    log(host, "%s 彻底失败：%s" % (job["id"], str(job.get("error"))[:200]))
    finally:
        lf.close()


def save_running(host, job):
    path = os.path.join(ROOT, host, "running", job["id"] + ".json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(job, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def cancel_requested(host, jid):
    """读取 running 文件里的取消标记；文件不在则看内存 job。"""
    p = os.path.join(ROOT, host, "running", jid + ".json")
    try:
        with open(p, encoding="utf-8") as f:
            return bool(json.load(f).get("cancel_requested"))
    except (OSError, ValueError):
        return False


def requeue_requested(host, jid):
    """读取 running 文件里的立即退出放回标记。"""
    p = os.path.join(ROOT, host, "running", jid + ".json")
    try:
        with open(p, encoding="utf-8") as f:
            return bool(json.load(f).get("requeue_requested"))
    except (OSError, ValueError):
        return False


def _sleep_watch(host, jid, seconds=3.0, step=0.4):
    """分段睡眠，收到 cancel_requested 或 requeue_requested 时立即唤醒。"""
    deadline = time.time() + seconds
    while time.time() < deadline:
        if cancel_requested(host, jid) or requeue_requested(host, jid):
            return
        time.sleep(min(step, max(0.05, deadline - time.time())))


def _move_running_to_pending_head(host, job, reason="stop_now"):
    """安全将 running 任务重置并放回 pending 头部（不累加 attempts）。"""
    dirs(host)
    jid = job["id"]
    with submit_lock(host):
        run_path = os.path.join(ROOT, host, "running", jid + ".json")
        if os.path.exists(run_path):
            try:
                disk_job = json.load(open(run_path, encoding="utf-8"))
                if isinstance(disk_job, dict):
                    job = disk_job
            except (OSError, ValueError):
                pass
        for k in (
            "prompt_id",
            "submitted_at",
            "submitted_epoch",
            "submission_uncertain",
            "requeue_requested",
            "requeue_requested_at",
            "error",
            "last_error",
            "engine_defer_count",
            "last_engine_error",
        ):
            job.pop(k, None)
        job["requeue_head"] = True
        job["requeued_at"] = now()
        job["requeued_epoch"] = time.time()
        job["requeue_count"] = int(job.get("requeue_count", 0)) + 1
        job["requeue_reason"] = reason or "stop_now"
        pend_path = os.path.join(ROOT, host, "pending", jid + ".json")
        _atomic_write_json(pend_path, job)
        with contextlib.suppress(OSError):
            os.remove(run_path)
        set_idem_state(host, job.get("idem_key"), "pending", jid)
    return jid


def requeue_running_job(host, reason="stop_now", wait_sec=3.0):
    """将指定主机 running 中的任务放回 pending 头部；worker 在跑则通知其尽快退出 do_job。"""
    dirs(host)
    run_dir = os.path.join(ROOT, host, "running")
    run_files = sorted(f for f in os.listdir(run_dir) if f.endswith(".json"))
    if not run_files:
        return []

    target_jids = []
    if worker_alive(host):
        for fn in run_files:
            p = os.path.join(run_dir, fn)
            try:
                job = json.load(open(p, encoding="utf-8"))
            except (OSError, ValueError):
                continue
            jid = job.get("id") or os.path.splitext(fn)[0]
            target_jids.append(jid)
            job["requeue_requested"] = True
            job["requeue_requested_at"] = now()
            job["requeue_reason"] = reason or "stop_now"
            save_running(host, job)

        deadline = time.time() + max(0.2, wait_sec)
        while time.time() < deadline:
            remaining = [j for j in target_jids if os.path.exists(os.path.join(run_dir, j + ".json"))]
            if not remaining:
                return target_jids
            if not worker_alive(host):
                break
            time.sleep(0.2)

    # worker 不在线（或等待后已退出），直接原子移回队列头部
    moved = []
    for fn in sorted(f for f in os.listdir(run_dir) if f.endswith(".json")):
        p = os.path.join(run_dir, fn)
        try:
            job = json.load(open(p, encoding="utf-8"))
        except (OSError, ValueError):
            continue
        jid = job.get("id") or os.path.splitext(fn)[0]
        if target_jids and jid not in target_jids:
            continue
        if not worker_alive(host):
            _move_running_to_pending_head(host, job, reason=reason)
            log(host, "%s 由 API 直接放回队列头部（worker 未运行）" % jid)
        moved.append(jid)
    return target_jids or moved


def set_node_state(host, state, reason="", requeue=False):
    """持久化更新节点状态，可选同步将 running 任务放回队列头部。"""
    hosts_cfg = hosts()
    if host not in hosts_cfg:
        raise ValueError("unknown host: %s" % host)
    if state not in VALID_NODE_STATES:
        raise ValueError("invalid state: %s" % state)
    dirs(host)
    ts = now()
    with _node_states_lock():
        raw = {}
        if os.path.exists(NODE_STATES_FILE):
            try:
                with open(NODE_STATES_FILE, encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    raw = loaded
            except (OSError, ValueError):
                raw = {}
        for h in hosts_cfg:
            if h not in raw or not isinstance(raw[h], dict):
                raw[h] = {"state": "active", "updated_at": "", "reason": "", "paused_reminded_at": ""}
        raw[host] = {
            "state": state,
            "updated_at": ts,
            "reason": str(reason or ""),
            "paused_reminded_at": "",
        }
        _atomic_write_json(NODE_STATES_FILE, raw)

    requeued = []
    if requeue:
        requeued = requeue_running_job(host, reason=reason or "stop_now")

    if state == "active" and not os.environ.get("GPUQ_NO_WORKER"):
        pend_dir = os.path.join(ROOT, host, "pending")
        if any(f.endswith(".json") for f in os.listdir(pend_dir)):
            ensure_worker(host)

    return {
        "ok": True,
        "node": host,
        "state": state,
        "updated_at": ts,
        "reason": str(reason or ""),
        "requeued": requeued,
    }


def finish_cancelled(host, job):
    """把 running 任务落进 cancelled（不写 out、不下载）。"""
    jid = job["id"]
    path = os.path.join(ROOT, host, "running", jid + ".json")
    if not os.path.exists(path):
        path = os.path.join(ROOT, host, "pending", jid + ".json")
    if os.path.exists(path):
        job["cancelled_at"] = now()
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(job, f, ensure_ascii=False)
        os.replace(path + ".tmp", path)
        os.replace(path, os.path.join(ROOT, host, "cancelled", jid + ".json"))
    set_idem_state(host, job.get("idem_key"), "cancelled", jid)
    return "cancelled"


def do_job(host, job):
    """True=done, False=confirmed terminal failure, None=uncertain, "cancelled"=取消, "requeued"=放回队列头部。"""
    url = hosts()[host]["url"]
    pid = job.get("prompt_id")
    if job.get("cancel_requested") or cancel_requested(host, job["id"]):
        return "cancelled"
    if job.get("requeue_requested") or requeue_requested(host, job["id"]):
        return "requeued"
    if not pid:
        if get_node_state(host) == "paused":
            return "requeued"
        if job.get("submission_uncertain"):
            job["error"] = "提交结果未知，禁止重提；需核对远端client_id后恢复"
            save_running(host, job)
            return None
        # 2026-12-03 手动模式：不再自动把 4090 切到 image（ComfyUI 只能由人在
        # 手动模式启动）。这里只探测，没启动就退回 pending 并提示，绝不盲提交。
        ok_engine, detail = comfy_ready_for_submit(host)
        if ok_engine:
            job.pop("last_engine_error", None)
            job.pop("engine_defer_count", None)
            log(host, "%s 引擎就绪：%s" % (job["id"], detail))
        else:
            if requeue_requested(host, job["id"]) or get_node_state(host) == "paused":
                return "requeued"
            job["last_engine_error"] = detail
            job["engine_defer_count"] = int(job.get("engine_defer_count", 0)) + 1
            save_running(host, job)
            log(host, "%s 引擎未就绪（第 %d 次），暂不提交：%s"
                % (job["id"], job["engine_defer_count"], detail))
            if job["engine_defer_count"] >= 60:
                job["retryable"] = False
                job["error"] = "引擎 30 分钟未就绪：" + detail
                save_running(host, job)
                return False
            return "deferred"
        if requeue_requested(host, job["id"]) or get_node_state(host) == "paused":
            return "requeued"
        try:
            queue = get_json(host, "/queue", timeout=10)
        except Exception as exc:
            if requeue_requested(host, job["id"]):
                return "requeued"
            job["error"] = "队列不可核验，未提交：" + type(exc).__name__
            save_running(host, job)
            return None
        if queue.get("queue_running") or queue.get("queue_pending"):
            job["error"] = "远端仍有任务，未提交；不抢占、不追加重复计算"
            save_running(host, job)
            return None
        if requeue_requested(host, job["id"]) or get_node_state(host) == "paused":
            return "requeued"
        # Persist intent before POST: even a process crash cannot cause a blind duplicate.
        job["submission_uncertain"] = True
        save_running(host, job)
        try:
            response = json.loads(http(url, "/prompt", {"prompt": job["workflow"],
                                  "client_id": "gpuq-" + job["id"]}, timeout=60))
            pid = response["prompt_id"]
        except urllib.error.HTTPError as exc:
            if requeue_requested(host, job["id"]):
                return "requeued"
            if 400 <= exc.code < 500:
                job["submission_uncertain"] = False
                job["retryable"] = False
                job["error"] = "提交被拒：HTTP %s" % exc.code
                save_running(host, job)
                return False
            job["error"] = "提交结果未知：HTTP %s；禁止自动重提" % exc.code
            save_running(host, job)
            return None
        except Exception as exc:
            if requeue_requested(host, job["id"]):
                return "requeued"
            job["error"] = "提交结果未知：%s；禁止自动重提" % type(exc).__name__
            save_running(host, job)
            return None
        job.update(prompt_id=pid, submitted_at=now(), submitted_epoch=time.time(),
                   submission_uncertain=False)
        save_running(host, job)
        log(host, "%s 提交 %s（模型 %s）" % (job["id"], pid[:8], job.get("model_key")))
    deadline = time.time() + max(1, job.get("timeout_s", 3600))
    missing = 0
    while time.time() < deadline:
        if job.get("cancel_requested") or cancel_requested(host, job["id"]):
            return "cancelled"
        if job.get("requeue_requested") or requeue_requested(host, job["id"]):
            return "requeued"
        try:
            history = get_json(host, "/history/" + pid, timeout=20)
            entry = history.get(pid)
            if not entry:
                queue = get_json(host, "/queue", timeout=10)
                alive = {p[1] for p in queue.get("queue_running", []) + queue.get("queue_pending", [])}
                missing = 0 if pid in alive else missing + 1
                if requeue_requested(host, job["id"]):
                    return "requeued"
                if missing >= 3:
                    job["error"] = "远端history和队列均无此prompt；保留记录待核对，禁止自动重提"
                    save_running(host, job)
                    return None
                _sleep_watch(host, job["id"], 3.0)
                continue
            status = entry.get("status") or {}
            if status.get("status_str") == "error":
                if requeue_requested(host, job["id"]):
                    return "requeued"
                messages = json.dumps(status.get("messages", []), ensure_ascii=False)
                job["retryable"] = "execution_interrupted" in messages
                job["error"] = "执行失败：" + messages[:500]
                save_running(host, job)
                return False
            if not status.get("completed"):
                _sleep_watch(host, job["id"], 3.0)
                continue
            if job.get("cancel_requested") or cancel_requested(host, job["id"]):
                return "cancelled"
            if job.get("requeue_requested") or requeue_requested(host, job["id"]):
                return "requeued"
            files = []
            for output in (entry.get("outputs") or {}).values():
                for kind in ("images", "videos", "gifs"):
                    files.extend(meta for meta in (output.get(kind) or [])
                                 if meta.get("type", "output") == "output")
            if not files:
                job.update(error="完成但没有产物", retryable=False)
                save_running(host, job)
                return False
            os.makedirs(job["out"], exist_ok=True)
            saved = []
            for index, meta in enumerate(files):
                query = urllib.parse.urlencode({"filename": meta.get("filename", ""),
                         "subfolder": meta.get("subfolder", ""), "type": meta.get("type", "output")})
                base = job["name"] if len(files) == 1 else "%s_%d" % (job["name"], index + 1)
                if job.get("link_only"):
                    # 媒体留在远端，只在本地落一个可点击播放的 .webloc
                    view_url = url + "/view?" + query
                    dst = os.path.join(job["out"], base + ".webloc")
                    plist = ('<?xml version="1.0" encoding="UTF-8"?>\n'
                             '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
                             '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
                             '<plist version="1.0"><dict><key>URL</key><string>%s</string></dict></plist>\n'
                             % view_url)
                    with open(dst + ".part", "w", encoding="utf-8") as fh:
                        fh.write(plist)
                    os.replace(dst + ".part", dst)
                    saved.append({"file": dst, "bytes": os.path.getsize(dst), "url": view_url})
                    continue
                raw = http(url, "/view?" + query, timeout=300)
                ext = os.path.splitext(meta.get("filename", ""))[1] or ".png"
                dst = os.path.join(job["out"], os.path.basename(base) + ext)
                with open(dst + ".part", "wb") as f:
                    f.write(raw)
                os.replace(dst + ".part", dst)
                saved.append({"file": dst, "bytes": len(raw)})
            job.update(files=saved, finished_at=now())
            job.pop("error", None)
            save_running(host, job)
            log(host, "%s 完成 %s" % (job["id"], ", ".join(os.path.basename(s["file"]) for s in saved)))
            return True
        except Exception as exc:
            if requeue_requested(host, job["id"]):
                return "requeued"
            job["error"] = "跟踪/下载暂不可用：%s；保留prompt，禁止重提" % type(exc).__name__
            save_running(host, job)
            _sleep_watch(host, job["id"], 3.0)
    job["error"] = "跟踪窗口到期 %ds；保留prompt_id，未取消远端、未重提" % job.get("timeout_s", 3600)
    save_running(host, job)
    return None



# ---------------------------------------------------------------- 查询

def status(host=None):
    for h in ([host] if host else hosts()):
        if not os.path.isdir(os.path.join(ROOT, h)):
            continue
        print("== %s (%s) ==" % (h, hosts()[h]["url"]))
        try:
            q = get_json(h, "/queue", timeout=5)
            print("  ComfyUI: running=%d pending=%d" % (len(q.get("queue_running", [])),
                                                        len(q.get("queue_pending", []))))
        except Exception as e:            # noqa: BLE001
            print("  ComfyUI: 连不上（%s）" % type(e).__name__)
        for d in ("running", "pending", "done", "failed", "cancelled", "abandoned"):
            dirpath = os.path.join(ROOT, h, d)
            fs = [f for f in os.listdir(dirpath) if f.endswith(".json")] if os.path.isdir(dirpath) else []
            print("  %-8s %d" % (d, len(fs)))
            if d in ("running", "pending"):
                for f in sorted(fs)[-5:]:
                    j = json.load(open(os.path.join(ROOT, h, d, f), encoding="utf-8"))
                    print("     - %s [%s] %s" % (j["id"], j.get("model_key"), j.get("name")))


def wait(jid, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        for h in hosts():
            for d in ("done", "failed"):
                p = os.path.join(ROOT, h, d, jid + ".json")
                if os.path.exists(p):
                    j = json.load(open(p, encoding="utf-8"))
                    print(json.dumps({"id": jid, "status": "ok" if d == "done" else "failed",
                                      "files": j.get("files"), "error": j.get("error")},
                                     ensure_ascii=False, indent=1))
                    return 0 if d == "done" else 1
        time.sleep(2)
    print(json.dumps({"id": jid, "status": "timeout"}, ensure_ascii=False))
    return 2


def doctor():
    for h, cfg in hosts().items():
        print("== %s ==" % h)
        try:
            st = get_json(h, "/system_stats", timeout=5)
            dev = (st.get("devices") or [{}])[0]
            print("  可达 | %s | 显存剩 %.1fG" % (dev.get("name", "?"), dev.get("vram_free", 0) / 2**30))
            q = get_json(h, "/queue", timeout=5)
            for p in q.get("queue_running", []):
                extra = p[3] if len(p) > 3 else {}
                print("  正在跑: %s client=%s" % (p[1][:8], str(extra.get("client_id"))[:18]))
            for p in q.get("queue_pending", []):
                extra = p[3] if len(p) > 3 else {}
                print("  排队中: %s client=%s" % (p[1][:8], str(extra.get("client_id"))[:18]))
            print("  worker: %s" % ("在跑" if worker_alive(h) else "没跑（提交时会自动拉起）"))
        except Exception as e:            # noqa: BLE001
            print("  不可达：%s" % e)


# ---------------------------------------------------------------- 摘要、历史均值与轻量 HTTP API

_VIDEO_MODEL_KEYWORDS = ("minimax", "h3", "wan", "ltx", "hunyuan", "svd", "cogvideo", "vhs")
_VIDEO_NODE_TYPES = frozenset(("VHS_VideoCombine", "SaveVideo", "SaveAnimatedWEBP", "SaveWEBM"))
_HIST_CACHE = {}
_HIST_CACHE_LOCK = threading.Lock()


def _is_video_job(job):
    mkey = str(job.get("model_key") or "").lower()
    if any(kw in mkey for kw in _VIDEO_MODEL_KEYWORDS):
        return True
    wf = job.get("workflow")
    if isinstance(wf, dict):
        for node in wf.values():
            if isinstance(node, dict) and node.get("class_type") in _VIDEO_NODE_TYPES:
                return True
    return False


def _default_model_estimate(model_key, is_video=False):
    mkey = str(model_key or "").lower()
    if "minimax" in mkey or "h3" in mkey:
        return 1500.0
    if "wan" in mkey:
        return 60.0
    if is_video:
        return 120.0
    return 30.0


def _compute_history_averages(host):
    """读取最近最多 100 条已完成记录，返回 (模型平均耗时字典, 最近完成信息)。"""
    cache_key = (ROOT, host)
    ts_now = time.time()
    with _HIST_CACHE_LOCK:
        cached = _HIST_CACHE.get(cache_key)
        if cached and (ts_now - cached["ts"] < 15.0):
            return cached["avgs"], cached["last_done"]

    done_dir = os.path.join(ROOT, host, "done")
    by_model = {}
    last_done_epoch = None
    last_done_has_task_id = False
    done_count_10m = 0

    if os.path.isdir(done_dir):
        files = sorted((f for f in os.listdir(done_dir) if f.endswith(".json")), reverse=True)[:100]
        for fn in files:
            p = os.path.join(done_dir, fn)
            try:
                j = json.load(open(p, encoding="utf-8"))
            except (OSError, ValueError):
                continue
            fe = j.get("finished_epoch")
            if not fe and j.get("finished_at"):
                try:
                    fe = time.mktime(time.strptime(j["finished_at"], "%Y-%m-%d %H:%M:%S"))
                except Exception:
                    fe = None
            if fe:
                if last_done_epoch is None or fe > last_done_epoch:
                    last_done_epoch = fe
                    last_done_has_task_id = bool(j.get("task_id"))
                if ts_now - fe <= 600.0:
                    done_count_10m += 1
            se = j.get("submitted_epoch")
            if fe and se:
                dur = float(fe) - float(se)
                if 1.0 <= dur <= 7200.0:
                    mkey = str(j.get("model_key") or "?")
                    lst = by_model.setdefault(mkey, [])
                    if len(lst) < 10:
                        lst.append(dur)

    avgs = {k: round(sum(v) / len(v), 1) for k, v in by_model.items() if v}
    age_sec = round(max(0.0, ts_now - last_done_epoch), 1) if last_done_epoch is not None else None
    last_done = {
        "age_sec": age_sec,
        "has_task_id": last_done_has_task_id,
        "done_count_10m": done_count_10m,
    }
    with _HIST_CACHE_LOCK:
        _HIST_CACHE[cache_key] = {"ts": ts_now, "avgs": avgs, "last_done": last_done}
    return avgs, last_done


def compute_has_active_batch(host, node_state, running_count, pending_count, last_done_info):
    if node_state != "active":
        return False
    if running_count > 0 or pending_count > 0:
        return True
    age = last_done_info.get("age_sec")
    if age is not None and age <= BATCH_GAP_GRACE_SEC:
        if last_done_info.get("has_task_id") or last_done_info.get("done_count_10m", 0) >= 2:
            return True
    return False


def _read_dir_jobs(dirpath):
    if not os.path.isdir(dirpath):
        return []
    out = []
    for fn in sorted(os.listdir(dirpath)):
        if not fn.endswith(".json"):
            continue
        p = os.path.join(dirpath, fn)
        try:
            j = json.load(open(p, encoding="utf-8"))
            if isinstance(j, dict):
                out.append((p, j))
        except (OSError, ValueError):
            continue
    return out


def build_summary():
    """汇总双机调度状态、当前/待跑队列、历史均值耗时与活跃批次标记。"""
    states = read_node_states()
    nodes_out = {}
    for h in hosts():
        st_info = states.get(h, {"state": "active", "updated_at": "", "reason": ""})
        node_state = st_info["state"]
        avgs, last_done = _compute_history_averages(h)

        run_items = _read_dir_jobs(os.path.join(ROOT, h, "running"))
        running_job = None
        if run_items:
            rj = run_items[0][1]
            r_vid = _is_video_job(rj)
            r_mkey = rj.get("model_key") or "?"
            running_job = {
                "id": rj.get("id", ""),
                "name": rj.get("name", ""),
                "model_key": r_mkey,
                "prompt_id": rj.get("prompt_id"),
                "submitted_at": rj.get("submitted_at"),
                "submitted_epoch": rj.get("submitted_epoch"),
                "created_at": rj.get("created_at"),
                "by": rj.get("by", ""),
                "task_id": rj.get("task_id", ""),
                "is_video": r_vid,
                "requeue_requested": bool(rj.get("requeue_requested")),
                "requeue_head": bool(rj.get("requeue_head")),
                "estimated_sec": avgs.get(r_mkey) or _default_model_estimate(r_mkey, r_vid),
            }

        pend_items = _read_dir_jobs(os.path.join(ROOT, h, "pending"))
        last_model = running_job["model_key"] if running_job else None
        _sort_pending_jobs(pend_items, last_model)
        pending_jobs = []
        for _, pj in pend_items:
            p_vid = _is_video_job(pj)
            p_mkey = pj.get("model_key") or "?"
            pending_jobs.append({
                "id": pj.get("id", ""),
                "name": pj.get("name", ""),
                "model_key": p_mkey,
                "priority": pj.get("priority", 0),
                "requeue_head": bool(pj.get("requeue_head")),
                "is_video": p_vid,
                "estimated_sec": avgs.get(p_mkey) or _default_model_estimate(p_mkey, p_vid),
                "by": pj.get("by", ""),
                "task_id": pj.get("task_id", ""),
                "created_at": pj.get("created_at", ""),
            })

        running_count = len(run_items)
        pending_count = len(pending_jobs)
        nodes_out[h] = {
            "state": node_state,
            "updated_at": st_info.get("updated_at", ""),
            "reason": st_info.get("reason", ""),
            "worker_alive": worker_alive(h),
            "has_active_batch": compute_has_active_batch(
                h, node_state, running_count, pending_count, last_done
            ),
            "running_count": running_count,
            "running_job": running_job,
            "pending_count": pending_count,
            "pending_jobs": pending_jobs,
            "avg_durations_sec": avgs,
            "last_done_age_sec": last_done.get("age_sec"),
        }

    any_batch = any(bool(v.get("has_active_batch")) for v in nodes_out.values())
    return {
        "ok": True,
        "ts": round(time.time(), 3),
        "now": now(),
        "has_active_batch": any_batch,
        "nodes": nodes_out,
    }


def _load_api_token():
    env_tok = (os.environ.get("GPUQ_API_TOKEN") or "").strip()
    if env_tok:
        return env_tok
    if os.path.exists(API_TOKEN_FILE):
        try:
            return open(API_TOKEN_FILE, encoding="utf-8").read().strip()
        except OSError:
            return ""
    return ""


_LAN_NETS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("100.64.0.0/10"),
)


def _is_lan_ip(ip_str):
    try:
        addr = ipaddress.ip_address(ip_str)
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
            addr = addr.ipv4_mapped
        return any(addr in net for net in _LAN_NETS)
    except ValueError:
        return False


class GpuqApiHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def _check_lan(self):
        client_ip = self.client_address[0] if self.client_address else ""
        if not _is_lan_ip(client_ip):
            self._send_json(403, {"ok": False, "error": "forbidden: non-LAN client %s" % client_ip})
            return False
        return True

    def _check_token(self):
        expected = _load_api_token()
        if not expected:
            return True
        got = (self.headers.get("X-GPUQ-Token") or "").strip()
        if not got:
            auth = (self.headers.get("Authorization") or "").strip()
            if auth.lower().startswith("bearer "):
                got = auth[7:].strip()
        if got and hmac.compare_digest(got, expected):
            return True
        self._send_json(401, {"ok": False, "error": "unauthorized: invalid or missing token"})
        return False

    def do_GET(self):
        if not self._check_lan():
            return
        path = urllib.parse.urlparse(self.path).path
        if path == "/health":
            self._send_json(200, {"ok": True, "now": now()})
            return
        if path == "/api/gpuq/summary":
            self._send_json(200, build_summary())
            return
        self._send_json(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        if not self._check_lan() or not self._check_token():
            return
        path = urllib.parse.urlparse(self.path).path
        length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(min(length, 1048576)) if length > 0 else b""
        raw_text = raw.decode("utf-8", "replace")
        if path == "/api/ops/alert":
            try:
                parsed = json.loads(raw_text) if raw_text.strip() else {}
            except Exception:
                parsed = None
            if isinstance(parsed, dict):
                title = str(parsed.get("title") or parsed.get("summary") or parsed.get("subject") or parsed.get("alert") or "运维告警 (Beszel)").strip()
                body = str(parsed.get("message") or parsed.get("content") or parsed.get("body") or parsed.get("text") or json.dumps(parsed, ensure_ascii=False, indent=2)).strip()
            else:
                title = "运维告警 (Beszel)"
                body = raw_text.strip() or "(empty alert payload)"
            ok, note = push_wx_alert(title, body)
            self._send_json(200, {"ok": True, "pushed": ok, "note": note})
            return

        try:
            payload = json.loads(raw_text) if raw_text else {}
        except Exception:
            self._send_json(400, {"ok": False, "error": "invalid json"})
            return
        if not isinstance(payload, dict):
            payload = {}

        parts = [p for p in path.split("/") if p]
        if len(parts) == 5 and parts[0] == "api" and parts[1] == "gpuq" and parts[2] == "node":
            node, action = parts[3], parts[4]
            if node not in hosts():
                self._send_json(404, {"ok": False, "error": "unknown node: %s" % node})
                return
            if action == "state":
                st = payload.get("state")
                if st not in VALID_NODE_STATES:
                    self._send_json(400, {"ok": False, "error": "invalid state: %r" % st})
                    return
                res = set_node_state(
                    node,
                    st,
                    reason=str(payload.get("reason") or ""),
                    requeue=bool(payload.get("requeue")),
                )
                self._send_json(200, res)
                return
            if action == "requeue":
                requeued = requeue_running_job(node, reason=str(payload.get("reason") or "api_requeue"))
                self._send_json(200, {"ok": True, "node": node, "requeued": requeued})
                return
            if action == "clear-pending":
                ids = payload.get("ids")
                if not isinstance(ids, list) or not ids:
                    self._send_json(400, {"ok": False, "error": "ids must be a non-empty list"})
                    return
                res = clear_pending_jobs(node, ids, reason=str(payload.get("reason") or "clear_pending"))
                self._send_json(200, res)
                return

        self._send_json(404, {"ok": False, "error": "not found"})


def _mark_paused_reminded(host, ts):
    """在 node_states.json 原子记录本轮 paused 已提醒，防止重复刷屏。"""
    with _node_states_lock():
        if not os.path.exists(NODE_STATES_FILE):
            return
        try:
            with open(NODE_STATES_FILE, encoding="utf-8") as f:
                raw = json.load(f)
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        entry = raw.get(host)
        if not isinstance(entry, dict) or entry.get("state") != "paused":
            return
        entry["paused_reminded_at"] = str(ts)
        _atomic_write_json(NODE_STATES_FILE, raw)


def push_wx_alert(title, body):
    """通过本地 GPUQ_WXPUSHER_ENV 配置的 WxPusher 推送告警（可选）。"""
    if os.environ.get("GPUQ_NO_PUSH"):
        return False, "GPUQ_NO_PUSH"
    creds = {}
    try:
        with open(WXPUSHER_ENV, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    creds[k.strip()] = v.strip()
    except OSError:
        creds = {}
    token, uid = creds.get("WXPUSHER_APP_TOKEN"), creds.get("WXPUSHER_UID")
    ok, note = False, "无凭证"
    if token and uid:
        payload = json.dumps({
            "appToken": token,
            "content": body,
            "summary": title[:100],
            "contentType": 1,
            "uids": [uid],
        }).encode("utf-8")
        req = urllib.request.Request(
            "https://wxpusher.zjiecode.com/api/send/message",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                resp = json.loads(r.read().decode("utf-8") or "{}")
            ok = bool(resp.get("success")) or resp.get("code") == 1000
            note = str(resp.get("msg") or resp.get("code"))
        except Exception as e:
            note = ("%s: %s" % (type(e).__name__, e))[:120]
    try:
        os.makedirs(os.path.dirname(PUSH_LOG_FILE), exist_ok=True)
        with open(PUSH_LOG_FILE, "a", encoding="utf-8") as f:
            f.write("%s\t%s\t%s\t%s\n" % (now(), "OK" if ok else "FAIL", title.replace("\t", " "), note))
    except OSError:
        pass
    return ok, note


def _fetch_engine_overview(host_name, timeout=3.0):
    cfg = hosts().get(host_name) or {}
    base = cfg.get("engine_url")
    if not base:
        return None
    try:
        req = urllib.request.Request(base.rstrip("/") + "/api/overview", headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8") or "{}")
    except Exception:
        return None


def reconcile_once(now_epoch=None, overview_fetcher=None, push_fn=None):
    """单次轻对账：
    1) 配置了 engine_url 的节点若 GAME_MODE=True 且 gpuq=active -> 单向标 paused
    2) 节点 engine_mode==conflict 连续 2 次 -> 推一次告警（解除前不刷屏）
    3) 任意节点 paused>=4h 且 pending>0 -> 推一次提醒并在 node_states.json 记标记
    """
    now_ep = float(time.time() if now_epoch is None else now_epoch)
    pusher = push_fn or push_wx_alert

    for host_name, hcfg in hosts().items():
        if not hcfg.get("engine_url") and overview_fetcher is None:
            continue
        ov = None
        try:
            ov = overview_fetcher() if overview_fetcher else _fetch_engine_overview(host_name)
        except Exception:
            ov = None
        if not isinstance(ov, dict):
            continue
        node_info = (ov.get("nodes") or {}).get(host_name)
        if not isinstance(node_info, dict):
            continue
        if node_info.get("game_mode") is True:
            cur_state = read_node_states().get(host_name, {}).get("state")
            if cur_state == "active":
                set_node_state(host_name, "paused", reason="reconcile_game_mode", requeue=False)
                print("[%s] [reconcile] %s GAME_MODE detected -> paused" % (now(), host_name), flush=True)

        eng_mode = node_info.get("engine_mode")
        trigger_conflict = False
        with _conflict_lock:
            if eng_mode == "conflict":
                _conflict_state["hits"] += 1
                if _conflict_state["hits"] >= 2 and not _conflict_state["alerted"]:
                    _conflict_state["alerted"] = True
                    trigger_conflict = True
            elif eng_mode is not None:
                _conflict_state["hits"] = 0
                _conflict_state["alerted"] = False
        if trigger_conflict:
            panel = hcfg.get("control_panel_url") or hcfg.get("engine_url") or "<control-panel>"
            pusher(
                f"[{host_name}] 双引擎显存冲突",
                f"检测到 {host_name} 同时占用多个 GPU 推理引擎，有显存溢出风险。请在控制面板 ({panel}) 解除冲突。",
            )

    states = read_node_states()
    for h in hosts():
        st = states.get(h) or {}
        if st.get("state") != "paused" or st.get("paused_reminded_at"):
            continue
        upd = st.get("updated_at") or ""
        if not upd:
            continue
        try:
            upd_ep = time.mktime(time.strptime(upd, "%Y-%m-%d %H:%M:%S"))
        except ValueError:
            continue
        if (now_ep - upd_ep) < PAUSED_REMIND_SEC:
            continue
        pend_dir = os.path.join(ROOT, h, "pending")
        try:
            p_cnt = sum(1 for f in os.listdir(pend_dir) if f.endswith(".json"))
        except OSError:
            p_cnt = 0
        if p_cnt > 0:
            ok, _ = pusher(
                "[%s] 已暂停超 4 小时，队列积压 %d 个任务" % (h, p_cnt),
                "%s 自 %s 起处于 paused 状态，当前有 %d 个待跑任务。如已空闲，请恢复节点接单。"
                % (h, upd, p_cnt),
            )
            if ok:
                ts_mark = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now_ep))
                _mark_paused_reminded(h, ts_mark)


def _reconcile_loop():
    while True:
        try:
            reconcile_once()
        except Exception as exc:
            print("[%s] [reconcile] error: %s: %s" % (now(), type(exc).__name__, exc), flush=True)
        time.sleep(max(5, RECONCILE_INTERVAL_SEC))


def run_api_server(bind_host="0.0.0.0", port=DEFAULT_API_PORT):
    ThreadingHTTPServer.allow_reuse_address = True
    httpd = ThreadingHTTPServer((bind_host, int(port)), GpuqApiHandler)
    threading.Thread(target=_reconcile_loop, name="gpuq-reconcile", daemon=True).start()
    print("[%s] gpuq API listening on http://%s:%s (reconcile=%ss)" % (now(), bind_host, port, RECONCILE_INTERVAL_SEC), flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def _cancel_pending_locked(host, jid, reason=""):
    """在 submit_lock 持有状态下把单个 pending 任务原子移到 cancelled，返回 True/False。"""
    if not isinstance(jid, str) or not jid or "/" in jid or "\\" in jid or ".." in jid:
        return False
    pending = os.path.join(ROOT, host, "pending", jid + ".json")
    if not os.path.exists(pending):
        return False
    try:
        with open(pending, encoding="utf-8") as f:
            job = json.load(f)
    except (OSError, ValueError):
        job = {"id": jid}
    job["cancelled_at"] = now()
    if reason:
        job["cancel_reason"] = reason
    dst = os.path.join(ROOT, host, "cancelled", jid + ".json")
    with open(dst + ".tmp", "w", encoding="utf-8") as f:
        json.dump(job, f, ensure_ascii=False)
    os.replace(dst + ".tmp", dst)
    with contextlib.suppress(OSError):
        os.remove(pending)
    set_idem_state(host, job.get("idem_key"), "cancelled", jid)
    return True


def clear_pending_jobs(host, ids, reason=""):
    """按明确 id 列表撤销 pending 任务（不碰 running，不提供全清以免误删新投任务）。"""
    if host not in hosts():
        raise ValueError("unknown node: %s" % host)
    dirs(host)
    seen = set()
    ordered_ids = []
    for raw in ids:
        if isinstance(raw, str) and raw and raw not in seen:
            seen.add(raw)
            ordered_ids.append(raw)
        elif not isinstance(raw, str) or not raw:
            ordered_ids.append(raw)

    cancelled = []
    skipped = []
    why = reason or "clear_pending_api"
    with submit_lock(host):
        for jid in ordered_ids:
            if _cancel_pending_locked(host, jid, reason=why):
                cancelled.append(jid)
                log(host, "%s 已从 pending 清空（%s）" % (jid, why))
            else:
                skipped.append(jid)
    return {"ok": True, "node": host, "cancelled": cancelled, "skipped": skipped}


def cancel(jid):
    for h in hosts():
        dirs(h)
        # pending：在 submit 锁下撤销（移入 cancelled，保留审计）
        pending = os.path.join(ROOT, h, "pending", jid + ".json")
        if os.path.exists(pending):
            with submit_lock(h):
                _cancel_pending_locked(h, jid)
            print("已撤销 %s（%s/pending → cancelled）" % (jid, h))
            return 0
        # running：绝不删除、绝不 /interrupt，只写原子标记
        running = os.path.join(ROOT, h, "running", jid + ".json")
        if os.path.exists(running):
            try:
                job = json.load(open(running, encoding="utf-8"))
            except (OSError, ValueError):
                job = {"id": jid}
            job["cancel_requested"] = True
            job["cancel_requested_at"] = now()
            tmp = running + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(job, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, running)
            print("已标记取消 %s（%s/running；等 worker 收尾，不中断远端）" % (jid, h))
            return 0
        state = job_state(h, jid)
        if state in ("done", "failed", "cancelled", "abandoned"):
            print("%s 已处于 %s，无需取消" % (jid, state))
            return 0
    print("没找到这个任务：%s" % jid)
    return 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("hosts")
    p = sub.add_parser("submit")
    for a in ("--host", "--workflow", "--out"):
        p.add_argument(a, required=True)
    p.add_argument("--name", default="")
    p.add_argument("--model-key", default="")
    p.add_argument("--priority", type=int, default=0)
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--by", default="")
    p.add_argument("--link-only", dest="link_only", action="store_true")
    p.add_argument("--task-id", dest="task_id", default="")
    p.add_argument("--idem-key", dest="idem_key", default="")

    p = sub.add_parser("run")
    for a in ("--host", "--workflow", "--out"):
        p.add_argument(a, required=True)
    p.add_argument("--name", default="")
    p.add_argument("--model-key", default="")
    p.add_argument("--priority", type=int, default=0)
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--by", default="")
    p.add_argument("--wait", type=int, default=3600)
    p.add_argument("--link-only", dest="link_only", action="store_true")
    p.add_argument("--task-id", dest="task_id", default="")
    p.add_argument("--idem-key", dest="idem_key", default="")

    p = sub.add_parser("worker")
    p.add_argument("--host", required=True)
    p.add_argument("--idle-exit", type=int, default=900)
    p.add_argument("--daemon", action="store_true")

    p = sub.add_parser("status")
    p.add_argument("--host", default="")
    p = sub.add_parser("wait")
    p.add_argument("job_id")
    p.add_argument("--timeout", type=int, default=3600)
    p = sub.add_parser("cancel")
    p.add_argument("job_id")
    sub.add_parser("doctor")

    p = sub.add_parser("serve")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=DEFAULT_API_PORT)

    sub.add_parser("summary")

    p = sub.add_parser("node-state")
    p.add_argument("node")
    p.add_argument("state", nargs="?", default="")
    p.add_argument("--reason", default="")
    p.add_argument("--requeue", action="store_true")

    a = ap.parse_args()
    if a.cmd == "hosts":
        print(json.dumps(hosts(), ensure_ascii=False, indent=1))
    elif a.cmd == "submit":
        submit(a)
    elif a.cmd == "run":
        jid = submit(a)
        sys.exit(wait(jid, a.wait))
    elif a.cmd == "worker":
        if a.daemon:
            ensure_worker(a.host)
            print("worker 已后台拉起")
        else:
            sys.exit(run_worker(a.host, a.idle_exit))
    elif a.cmd == "status":
        status(a.host or None)
    elif a.cmd == "wait":
        sys.exit(wait(a.job_id, a.timeout))
    elif a.cmd == "cancel":
        sys.exit(cancel(a.job_id))
    elif a.cmd == "doctor":
        doctor()
    elif a.cmd == "serve":
        run_api_server(a.host, a.port)
    elif a.cmd == "summary":
        print(json.dumps(build_summary(), ensure_ascii=False, indent=1))
    elif a.cmd == "node-state":
        if a.state:
            print(json.dumps(set_node_state(a.node, a.state, reason=a.reason, requeue=a.requeue),
                             ensure_ascii=False, indent=1))
        else:
            print(json.dumps(read_node_states().get(a.node, {}), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    main()
