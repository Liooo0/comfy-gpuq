# comfy-gpuq

[![CI](https://github.com/Liooo0/comfy-gpuq/actions/workflows/ci.yml/badge.svg)](https://github.com/Liooo0/comfy-gpuq/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-zero%20(stdlib%20only)-brightgreen.svg)](#)

**Single-writer GPU job queue & scheduler for multi-session / multi-agent ComfyUI setups — exclusive `fcntl` worker locks, same-model batching to eliminate VRAM thrashing, automatic SSH LocalForward tunneling, interruption recovery, and node state management. Zero external dependencies.**

面向多会话 / 多 AI Agent 共用本地 GPU 集群的 **ComfyUI 单写者排队调度器**（纯 Python 标准库、零依赖）：根治多客户端直连 `/prompt` 与 `/interrupt` 导致的显存 OOM、模型反复换入换出与任务互相打断。

## Why Single-Writer Queueing Matters

When multiple scripts, notebooks, or AI agents talk directly to ComfyUI:
1. **VRAM thrashing & OOM**: alternating between two heavy models reloads weights every job.
2. **Silent job destruction**: any client calling `/interrupt` kills someone else's running render.
3. **Zero observability**: nobody knows which agent owns the GPU or why a render disappeared.

`comfy-gpuq` enforces **exactly one writer per GPU** via `fcntl.flock` exclusive locks. Clients only enqueue jobs (`~/.gpuq/<host>/pending/`), never call `/interrupt`, and let the worker serialize execution.

```
Agent A / Script B / CLI
         │  submit (atomic JSON into ~/.gpuq/<host>/pending/)
         ▼
   Single Worker (fcntl exclusive lock per GPU)
     ├── Same-model batching (minimizes weight reload overhead)
     ├── Auto SSH LocalForward tunnel (for 127.0.0.1-only remote ComfyUI)
     ├── Auto-requeue on external execution_interrupted (up to 3 attempts)
     └── Node states: active / draining / paused + HTTP status API
         │
         ▼
     ComfyUI /prompt  ──► Output files copied to job's --out directory
```

## Quick Start

```bash
git clone https://github.com/Liooo0/comfy-gpuq.git
cd comfy-gpuq

# 1. Configure your ComfyUI host(s)
mkdir -p ~/.gpuq
cp hosts.example.json ~/.gpuq/hosts.json
# Edit ~/.gpuq/hosts.json with your local / LAN / SSH-tunnel endpoints

# 2. Check configured hosts & health
python3 gpuq.py hosts
python3 gpuq.py doctor

# 3. Submit a ComfyUI API workflow JSON and wait for outputs
python3 gpuq.py run --host gpu-local --workflow workflow_api.json --out ./out --name shot01

# 4. Or submit asynchronously and inspect queue
python3 gpuq.py submit --host gpu-local --workflow workflow_api.json --out ./out --name shot02
python3 gpuq.py status
```

### Python Client Library (`gpuq_client.py`)

Drop-in replacement for scripts that previously called `POST /prompt` directly:

```python
from gpuq_client import submit_and_wait

res = submit_and_wait(
    host="gpu-local",
    workflow=workflow_dict,
    out_dir="./out",
    name="shot01",
    timeout=1800,
    by="my-pipeline",
)
print(res["status"], res["files"], res["seconds"])
```

## Core Commands

| Command | Description |
| :--- | :--- |
| `gpuq.py submit` / `run` | Enqueue workflow JSON (or enqueue + wait for output files) |
| `gpuq.py worker --host <h> --daemon` | Run single-writer daemon (auto-exits if idle; second instance exits immediately via `fcntl`) |
| `gpuq.py status [--host <h>]` | Show active/pending/done/failed jobs and node state |
| `gpuq.py doctor` | Check ComfyUI reachability, SSH tunnel status, and worker liveness |
| `gpuq.py cancel <job_id>` | Safely cancel a queued job without interrupting another running job |
| `gpuq.py serve` | Start local/LAN HTTP status & node-state control API (optional token auth via `GPUQ_API_TOKEN`) |

## Testing

```bash
python3 -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)
