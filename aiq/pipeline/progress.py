"""后台任务进度持久化（面板监控/卡死检测共用）。

周期、回测、训练分别写 <task>_progress.json 到 data_dir：
  {"task", "cycle_id"/"run_id", "phase", "pct", "msg", "status",
   "error", "ts", "ts_str", "pid"}
status: running / done / error / skipped
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from aiq.common.timezone import now as now_cn

TASKS = ("cycle", "backtest", "train")


def progress_path(cfg: dict, task: str) -> Path:
    return Path(cfg["paths"]["data_dir"]) / f"{task}_progress.json"


def write_progress(cfg: dict, task: str, phase: str, pct: int, msg: str,
                   status: str = "running", error: str | None = None,
                   run_id: str | None = None) -> None:
    """写任务进度（原子写 tmp+rename + 跨进程锁，P3-5），失败仅告警不阻断任务。

    锁名与任务锁分离（{task}_progress），避免与 exclusive 任务锁互相阻塞。
    """
    if task not in TASKS:
        task = "task"
    try:
        from aiq.common.task_lock import acquire_task_lock, release_task_lock
        path = progress_path(cfg, task)
        path.parent.mkdir(parents=True, exist_ok=True)
        acquired = acquire_task_lock(str(path.parent), f"{task}_progress")
        if not acquired:
            return  # 已有写者（并发周期/面板 force），本次更新跳过
        try:
            data = {"task": task, "run_id": run_id or "", "phase": str(phase),
                    "pct": int(pct), "msg": str(msg), "status": status,
                    "error": error, "ts": time.time(),
                    "ts_str": now_cn().strftime("%Y-%m-%d %H:%M:%S"),
                    "pid": os.getpid()}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
        finally:
            release_task_lock(str(path.parent), f"{task}_progress")
    except Exception:  # noqa: BLE001
        pass


def read_progress(cfg: dict, task: str) -> dict | None:
    try:
        path = progress_path(cfg, task)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        pass
    return None
