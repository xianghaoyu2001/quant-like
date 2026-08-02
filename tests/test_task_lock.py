"""通用任务锁测试（P2-3）。"""

from __future__ import annotations

import threading

from aiq.common.task_lock import (acquire_task_lock, exclusive,
                                  release_task_lock)


def test_lock_exclusive_within_process(tmp_path):
    """同进程内第二次获取失败，释放后可再获取。"""
    d = str(tmp_path)
    assert acquire_task_lock(d, "train") is True
    assert acquire_task_lock(d, "train") is False      # 同进程线程锁挡住
    release_task_lock(d, "train")
    assert acquire_task_lock(d, "train") is True
    release_task_lock(d, "train")


def test_lock_cross_thread(tmp_path):
    """不同线程不能同时持有。"""
    d = str(tmp_path)
    got: list[bool] = []

    def _worker():
        got.append(acquire_task_lock(d, "backtest"))

    assert acquire_task_lock(d, "backtest") is True
    t = threading.Thread(target=_worker)
    t.start()
    t.join()
    assert got == [False]
    release_task_lock(d, "backtest")


def test_exclusive_decorator(tmp_path, monkeypatch):
    """独占装饰器：锁占用时返回 skipped_busy，正常时执行函数。"""
    d = str(tmp_path)

    @exclusive("train")
    def _fn(cfg=None, x: int = 0) -> str:
        return f"done{x}"

    monkeypatch.setattr("aiq.config.load_config",
                        lambda: {"paths": {"data_dir": d}})
    assert _fn(x=1) == "done1"
    # 占用锁后第二次调用跳过
    assert acquire_task_lock(d, "train") is True
    assert _fn(x=2) == "skipped_busy_train"
    release_task_lock(d, "train")
    assert _fn(x=3) == "done3"
