"""通用单任务文件锁（跨进程）：训练/回测/周期互斥，防并发互踩（P2-3）。

线程级锁防同进程并发；文件锁防多进程并发（写入 PID，崩溃后自动失效）。
锁获取失败返回 False 时调用方应跳过本次执行。
"""

from __future__ import annotations

import functools
import logging
import os
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

_locks: dict[str, threading.Lock] = {}


def _pid_alive(pid: int) -> bool:
    """进程存活检查（Windows 用 OpenProcess，避免 os.kill(pid,0) 的 CTRL_C 副作用）。"""
    if os.name == "nt":
        import ctypes
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not h:
            return False
        ctypes.windll.kernel32.CloseHandle(h)
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def acquire_task_lock(data_dir: str, name: str) -> bool:
    """尝试获取锁；已被本进程或其他存活进程持有返回 False。"""
    tlock = _locks.setdefault(name, threading.Lock())
    if not tlock.acquire(blocking=False):
        return False
    path = Path(data_dir) / f"{name}.lock"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            pid = int(path.read_text().strip() or "0")
            if pid != os.getpid() and _pid_alive(pid):
                tlock.release()
                return False
        path.write_text(str(os.getpid()))
        return True
    except Exception:  # noqa: BLE001
        tlock.release()
        return True  # 锁检查失败不阻塞（保守：宁可并发也不中断任务）


def release_task_lock(data_dir: str, name: str) -> None:
    path = Path(data_dir) / f"{name}.lock"
    try:
        if path.exists() and path.read_text().strip() == str(os.getpid()):
            path.unlink(missing_ok=True)
    finally:
        _locks.get(name, threading.Lock()).release()


def exclusive(name: str):
    """装饰器：使函数在 data_dir 下单实例运行（跨进程文件锁）。

    函数签名需以 cfg（可为 None）为首参；锁被占用时返回 "skipped_busy_{name}"。
    """

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(cfg=None, *args, **kwargs):
            from aiq.config import load_config
            cfg = cfg or load_config()
            if not acquire_task_lock(cfg["paths"]["data_dir"], name):
                logger.warning("已有 %s 任务在运行，跳过本次", name)
                return f"skipped_busy_{name}"
            try:
                return fn(cfg, *args, **kwargs)
            finally:
                release_task_lock(cfg["paths"]["data_dir"], name)

        return wrapper

    return deco
