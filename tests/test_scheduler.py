"""调度器线程池隔离测试（P3-4）。"""

from __future__ import annotations

from aiq.scheduler import jobs


def test_scheduler_train_executor_isolated():
    """retrain_check 使用独立单 worker 执行器，不占默认周期线程池。"""
    cfg = {
        "schedule": {"timezone": "Asia/Shanghai",
                     "intraday_interval_minutes": 30, "intraday_times": [],
                     "daily_update": "15:30", "retrain_check": "sun 20:00"},
        "push": {"close_summary_time": "15:05"},
    }
    sched = jobs.build_scheduler(cfg)
    try:
        assert "train" in sched._executors
        job = sched.get_job("retrain_check")
        assert job is not None
        assert job.executor == "train"
        # 周期作业仍在默认执行器
        cyc = sched.get_job("intraday_0935")
        assert cyc is not None and cyc.executor == "default"
    finally:
        try:
            sched.shutdown(wait=False)
        except Exception:  # noqa: BLE001 未 start 时 shutdown 可能抛错
            pass
