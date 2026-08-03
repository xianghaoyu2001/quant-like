"""SimpleScheduler：主线程驱动的简易 cron 调度（替代 APScheduler 后台线程）。

背景：PyInstaller 冻结 exe 中 APScheduler 的 BackgroundScheduler 线程
不可靠（v2 exe 实测 09:35/10:05 均未触发）。本实现由 cmd_run 主循环
驱动，每 20 秒检查一次时间表。

v3 修复（实测 11:11 后主循环卡死，11:35 未触发）：
  1. 不用 threading.Event.wait(timeout)（冻结 exe 下可能永久阻塞）→ time.sleep
  2. 作业在线程中执行（tick 主循环永不阻塞；防重入用 running 集合）

cron spec 格式：
  - "HH:MM"          工作日（周一~周五）执行
  - "sun HH:MM"      指定星期（sun/mon/.../sat）执行
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from aiq.common.timezone import now as now_cn

logger = logging.getLogger(__name__)

_WEEKDAY = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}
_TICK = 20  # 秒


@dataclass
class Job:
    job_id: str
    spec: str          # "HH:MM" 或 "sun HH:MM"
    fn: Callable[[], None]
    executor: str = "default"


def parse_spec(spec: str) -> tuple[int | None, int, int]:
    """解析 "HH:MM" 或 "sun HH:MM" → (weekday|None, hour, minute)。"""
    parts = str(spec).split()
    if len(parts) == 1:
        hh, mm = parts[0].split(":")
        return None, int(hh), int(mm)
    day, clock = parts
    hh, mm = clock.split(":")
    return _WEEKDAY.get(day.lower(), None), int(hh), int(mm)


def match(now: datetime, spec: str) -> bool:
    """当前时刻是否命中 spec（分钟级窗口）。"""
    wd, hh, mm = parse_spec(spec)
    if now.hour != hh or now.minute != mm:
        return False
    if wd is not None:
        return now.weekday() == wd
    return now.weekday() < 5  # 未指定星期 = 工作日（周一~周五）


class SimpleScheduler:
    def __init__(self, jobs: list[Job]):
        self.jobs = jobs
        self._fired: dict[str, str] = {}     # job_id -> date（按日去重）
        self._running: set[str] = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def _tick(self) -> None:
        now = now_cn()
        day = now.strftime("%Y-%m-%d")
        for job in self.jobs:
            if self._fired.get(job.job_id) == day:
                continue  # 今日已执行
            if not match(now, job.spec):
                continue
            with self._lock:
                if job.job_id in self._running:
                    logger.warning("job %s 仍在运行（防重入跳过本轮）", job.job_id)
                    continue
                self._fired[job.job_id] = day
                self._running.add(job.job_id)
            logger.info("触发 job %s（spec=%s）", job.job_id, job.spec)
            # 作业在线程中执行：tick 主循环永不阻塞（周期 6-8 分钟不挡后续触发）
            t = threading.Thread(target=self._run_job, args=(job,),
                                 daemon=True, name=job.job_id)
            t.start()

    def _run_job(self, job: Job) -> None:
        try:
            job.fn()
        except Exception as e:  # noqa: BLE001
            logger.exception("job %s 执行失败: %s", job.job_id, e)
        finally:
            with self._lock:
                self._running.discard(job.job_id)

    def run_forever(self) -> None:
        logger.info("SimpleScheduler 启动，作业：%s",
                    ", ".join(f"{j.job_id}({j.spec})" for j in self.jobs))
        while not self._stop.is_set():
            try:
                self._tick()
            except Exception as e:  # noqa: BLE001
                logger.exception("调度 tick 异常（继续）: %s", e)
            # 注意：不用 Event.wait(timeout)——冻结 exe 下实测可永久阻塞，
            # 导致主循环卡死、后续周期全部错过（11:35 未触发事故）
            time.sleep(_TICK)


def build_simple_jobs(cfg: dict) -> list[Job]:
    """按配置构建作业表。"""
    from aiq.pipeline.auto import resolve_intraday_times
    from aiq.pipeline.cycle import run_cycle
    from aiq.scheduler.jobs import (close_summary, daily_update,
                                    retrain_check, weight_calibrate)

    jobs: list[Job] = []
    for t in resolve_intraday_times(cfg):
        jobs.append(Job(f"intraday_{t.replace(':', '')}", t, lambda: run_cycle()))
    summary = str(cfg["push"].get("close_summary_time", "15:05"))
    jobs.append(Job("close_summary", summary, close_summary))
    daily = str(cfg["schedule"].get("daily_update", "15:30"))
    jobs.append(Job("daily_update", daily, daily_update))
    retrain = str(cfg["schedule"].get("retrain_check", "sun 20:00"))
    jobs.append(Job("retrain_check", retrain, retrain_check, executor="train"))
    cal = str(cfg["schedule"].get("weight_calibrate", "sun 06:00"))
    jobs.append(Job("weight_calibrate", cal, weight_calibrate))
    return jobs
