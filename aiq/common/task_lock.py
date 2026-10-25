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
        # P1-7（2026-10-25 审查，已复核·证实）：仅凭 OpenProcess 成功就判"存活"
        # 会把**僵尸**（已退出但句柄/进程对象尚未释放）当成活进程 → 任务锁被
        # 永久占用 → 之后的训练/回测恒 `skipped_busy`（现象：任务"成功"了但
        # 进度停在某个百分比不再前进）。必须再查 GetExitCodeProcess，只有仍是
        # STILL_ACTIVE(259) 才算活。
        import ctypes
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        h = ctypes.windll.kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not h:
            return False
        try:
            code = ctypes.c_ulong(0)
            ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
            if not ok:
                return False
            return int(code.value) == STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(h)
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

    ## 锁作用域（2026-10-23）：`AIQ_TASK_LOCK_SUFFIX`

    默认是**全机单实例**（生产要的就是这个：同一时刻只允许一个训练/周期）。
    但做**实验网格**时这个语义会致命——多个变体并行提交时只有 1 个能真跑，
    其余立刻返回 "skipped_busy_train"，矩阵变成串行。

    设置环境变量 `AIQ_TASK_LOCK_SUFFIX=<任意标识>` 后，锁文件名变成
    `{name}_{suffix}.lock`，即**同 name 的不同 suffix 互不阻塞**。
    只读训练 + 注册表短事务，并行是安全的（每个变体写自己的模型文件）。
    不设置该变量时行为与改造前**完全一致**。
    """
    import os as _os

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(cfg=None, *args, **kwargs):
            from aiq.config import load_config
            cfg = cfg or load_config()
            _sfx = (_os.environ.get("AIQ_TASK_LOCK_SUFFIX") or "").strip()
            _lname = f"{name}_{_sfx}" if _sfx else name
            if not acquire_task_lock(cfg["paths"]["data_dir"], _lname):
                logger.warning("已有 %s 任务在运行，跳过本次", _lname)
                return f"skipped_busy_{_lname}"
            try:
                return fn(cfg, *args, **kwargs)
            finally:
                release_task_lock(cfg["paths"]["data_dir"], _lname)

        return wrapper

    return deco
