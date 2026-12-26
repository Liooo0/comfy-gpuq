#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gpuq_client.py — 给老脚本用的排队客户端（库，不是命令行）

老脚本自己 POST /prompt 会绕过队列、和别的会话互相打断。这里提供两个函数：

    from gpuq_client import submit_and_wait, submit_only

    submit_and_wait(host="gpu-local", workflow=wf, out_dir="./out",
                    name="镜05", timeout=3600, by="my-pipeline")
    # -> {"status": "ok", "files": [绝对路径...], "seconds": 123.4}

内部就是写 ~/.gpuq/<host>/pending/，再由唯一 worker 串行提交，绝不直连 /interrupt。
"""

import json
import os
import sys
import time
import uuid

BIN = os.path.dirname(os.path.abspath(__file__))
if BIN not in sys.path:
    sys.path.insert(0, BIN)

import gpuq  # noqa: E402


def submit_only(host, workflow, out_dir, name, timeout=3600, by="unknown",
                priority=0, model_key=None):
    """只入队，返回 job_id。"""
    gpuq.hosts()                                   # 保证 hosts.json 存在
    gpuq.dirs(host)
    jid = "%s_%s" % (time.strftime("%m%d-%H%M%S"), uuid.uuid4().hex[:6])
    wf = {k: v for k, v in workflow.items() if isinstance(v, dict) and "class_type" in v}
    job = {
        "id": jid,
        "host": host,
        "workflow": wf,
        "out": os.path.abspath(out_dir),
        "name": name or jid,
        "model_key": model_key or gpuq.guess_model(wf),
        "priority": priority,
        "timeout_s": timeout,
        "attempts": 0,
        "by": by,
        "created_at": gpuq.now(),
    }
    path = os.path.join(gpuq.ROOT, host, "pending", jid + ".json")
    json.dump(job, open(path + ".tmp", "w", encoding="utf-8"), ensure_ascii=False)
    os.replace(path + ".tmp", path)
    gpuq.ensure_worker(host)
    return jid


def submit_and_wait(host, workflow, out_dir, name, timeout=3600, by="unknown",
                    priority=0, model_key=None, poll=2.0, verbose=False):
    """入队并阻塞等待结果。返回 dict：status / files / seconds / error。"""
    jid = submit_only(host, workflow, out_dir, name, timeout, by, priority, model_key)
    t0 = time.time()
    while time.time() - t0 < timeout + 600:
        for d in ("done", "failed"):
            p = os.path.join(gpuq.ROOT, host, d, jid + ".json")
            if os.path.exists(p):
                j = json.load(open(p, encoding="utf-8"))
                files = [f["file"] for f in (j.get("files") or [])]
                res = {"status": "ok" if d == "done" else "failed",
                       "job_id": jid, "files": files,
                       "error": j.get("error"), "seconds": round(time.time() - t0, 1)}
                if verbose:
                    print("[gpuq] %s %s (%.1fs)" % (jid, res["status"], res["seconds"]), flush=True)
                return res
        time.sleep(poll)
    return {"status": "timeout", "job_id": jid, "files": [], "seconds": round(time.time() - t0, 1)}


if __name__ == "__main__":
    print(__doc__)
    print("当前队列状态：")
    gpuq.status()
