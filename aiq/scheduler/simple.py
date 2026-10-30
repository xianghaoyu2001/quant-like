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
import os
import sys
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


# P2-20（2026-10-25 审查，已复核·证实）：允许的**补跑宽限**（分钟）。
_GRACE_MINUTES = 15


def match(now: datetime, spec: str) -> bool:
    """当前时刻是否**精确命中** spec 的分钟（保留给需要严格判定的调用方）。"""
    wd, hh, mm = parse_spec(spec)
    if now.hour != hh or now.minute != mm:
        return False
    if wd is not None:
        return now.weekday() == wd
    return now.weekday() < 5  # 未指定星期 = 工作日（周一~周五）


def _target_today(now: datetime, spec: str) -> datetime | None:
    """今日该 spec 的目标时刻；若 spec 的星期与今日不符返回 None。"""
    wd, hh, mm = parse_spec(spec)
    if wd is not None:
        if now.weekday() != wd:
            return None
    elif now.weekday() >= 5:
        return None
    return now.replace(hour=hh, minute=mm, second=0, microsecond=0)


def should_fire(now: datetime, spec: str,
                grace_minutes: int = _GRACE_MINUTES) -> bool:
    """是否落在触发窗口 [目标时刻, 目标时刻+宽限] 内（P2-20）。

    旧实现要求 `now.hour==hh and now.minute==mm`（精确到分钟），而 tick 间隔
    20 秒、`_fired` 按日去重且**无补跑** —— 只要主循环在目标那一分钟没跑到
    （大作业持 GIL、进程刚被拉起、线程争用），该槽位就**永久静默丢弃**。
    实证：10-23 的 14:00 槽位连 skip 行都没有，liveness 14:56 才以
    "最近成功周期 116 分钟 > 90"告警，止损/止盈空窗近 2 小时。
    """
    tgt = _target_today(now, spec)
    if tgt is None:
        return False
    delta = (now - tgt).total_seconds()
    return 0 <= delta <= max(0, int(grace_minutes)) * 60


def missed(now: datetime, spec: str,
           grace_minutes: int = _GRACE_MINUTES) -> bool:
    """今日该槽位是否已**彻底错过**（超出宽限仍未执行）——用于告警，不补跑。

    宽限之外不再补跑是刻意的：60 分钟间隔的盘中作业若补跑 40 分钟前的槽位，
    会与下一槽位撞车，历史/推送语义都会乱。所以只把"静默丢失"变成"显式告警"。
    """
    tgt = _target_today(now, spec)
    if tgt is None:
        return False
    return (now - tgt).total_seconds() > max(0, int(grace_minutes)) * 60


class SimpleScheduler:
    def __init__(self, jobs: list[Job]):
        self.jobs = jobs
        self._fired: dict[str, str] = {}     # job_id -> date（按日去重）
        self._missed: dict[str, str] = {}    # job_id -> date（已告警过"错过"的日子）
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
            if not should_fire(now, job.spec):
                # P2-20：超出宽限仍未执行 → 每天告警一次（把静默丢失变显式）
                if (missed(now, job.spec)
                        and self._missed.get(job.job_id) != day):
                    self._missed[job.job_id] = day
                    logger.warning(
                        "job %s 错过今日 %s 槽位（宽限 %d 分钟内容器未能执行）"
                        "——查调度主循环是否停滞、进程是否被拉起",
                        job.job_id, job.spec, _GRACE_MINUTES)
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
        self._last_tick = time.time()
        # P（2026-08-04 审计 F1）：看门狗——冻结 exe 下主循环实测会静默卡死
        # （08-04 06:13 后 9.5h 无任何活动无异常日志，白天 intraday 作业全错过
        # = 盘中止损止盈空档）。daemon 线程监测 heartbeat，stall 超时自动
        # execv 重启自身（锁文件随进程退出自动释放）。
        try:
            _stall_s = float(os.environ.get("AIQ_WATCHDOG_STALL_MINUTES", "10")) * 60
        except (TypeError, ValueError):
            _stall_s = 600.0

        def _watchdog() -> None:
            while True:
                time.sleep(60)
                if time.time() - self._last_tick > _stall_s:
                    logger.critical(
                        "调度主循环已停滞 %.0f 分钟（无 tick），自动重启调度器",
                        _stall_s / 60)
                    try:
                        os.execv(sys.executable, [sys.executable] + sys.argv)
                    except Exception as e:  # noqa: BLE001
                        logger.critical("execv 重启失败，强制退出: %s", e)
                        os._exit(1)

        threading.Thread(target=_watchdog, daemon=True,
                         name="scheduler_watchdog").start()
        while not self._stop.is_set():
            try:
                self._tick()
            except Exception as e:  # noqa: BLE001
                logger.exception("调度 tick 异常（继续）: %s", e)
            self._last_tick = time.time()
            # 注意：不用 Event.wait(timeout)——冻结 exe 下实测可永久阻塞，
            # 导致主循环卡死、后续周期全部错过（11:35 未触发事故）
            time.sleep(_TICK)


def _spawn_cli_subprocess(*args: str) -> None:
    """P（2026-08-24 OOM 根治）：重作业统一子进程隔离执行（fire-and-forget）。

    事故：进程内执行的重作业（intraday 周期 / 15:30 daily_update 全市场增量）
    每次加载全市场数据且不释放——实测调度器半天 178MB→4.6GB 打爆 16GB 物理内存，
    周期连环 OOM + Guard2 内存自愈杀进程 → 重启再跑再爆死循环（当日 13:00/
    13:30/14:00 周期与 15:30 日线更新全部中断）。子进程跑完退出、内存归还系统；
    CLI 侧 task_lock 互斥（多触发源/双实例安全）；日志走同一 aiq.log。"""
    import subprocess as _sp
    from pathlib import Path as _P
    if getattr(sys, "frozen", False):
        _exe = _P(sys.executable).resolve().parent / "aiq.exe"
        _cmd, _cwd = [str(_exe), *args], str(_exe.parent)
    else:
        _cmd = [sys.executable, "-m", "aiq.cli", *args]
        _cwd = str(_P(__file__).resolve().parents[2])
    _env = dict(os.environ)
    _env["PYTHONIOENCODING"] = "utf-8"
    # 2026-10-30 用户反馈：每个周期都会闪出一个 cmd/终端窗口（弹完即退）。
    # 原因：调度器自身无控制台（hidden/服务方式启动），子进程 Popen 未指定
    # creationflags → Windows 为每个周期/daily_update 新建一个控制台窗口。
    # 修复：CREATE_NO_WINDOW（Windows）；POSIX 保持 0。
    _flags = 0
    if os.name == "nt":
        _flags = getattr(_sp, "CREATE_NO_WINDOW", 0x08000000)
    _sp.Popen(_cmd, cwd=_cwd, env=_env,
              stdout=_sp.DEVNULL, stderr=_sp.DEVNULL,
              creationflags=_flags)


def build_simple_jobs(cfg: dict) -> list[Job]:
    """按共享作业清单构建作业表（P：spec 唯一来源 = scheduler/specs.py）。"""
    from functools import partial
    from aiq.scheduler.jobs import (close_summary, retrain_check,
                                valuation_backfill)
    from aiq.scheduler.specs import build_job_specs

    # P（2026-08-24）：close_summary（轻量聚合+推送）/ retrain_check（查询+条件
    # 触发）/ valuation_backfill（周日低频）保留进程内；重内存作业（周期/盘后
    # 全市场更新）全部子进程隔离。daily_update ≡ cli fetch（cmd_fetch 调同一
    # jobs.daily_update，逻辑零分叉）。
    fn_map = {"close_summary": close_summary,
              "daily_update": partial(_spawn_cli_subprocess, "fetch"),
              "retrain_check": retrain_check,
              "valuation_backfill": valuation_backfill}
    jobs: list[Job] = []
    for sp in build_job_specs(cfg):
        if sp.job_id.startswith("intraday_"):
            jobs.append(Job(sp.job_id, sp.spec,
                            partial(_spawn_cli_subprocess, "cycle", "--force"),
                            sp.executor))
        else:
            jobs.append(Job(sp.job_id, sp.spec, fn_map[sp.job_id], sp.executor))
    return jobs
