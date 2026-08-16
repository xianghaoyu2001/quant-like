"""调度作业清单（双调度器共享）。

APScheduler（dev：scheduler/jobs.py）与 SimpleScheduler（exe：
scheduler/simple.py）消费同一份 spec，避免"同一组作业两套时间表"漂移。
cron spec 格式：\"HH:MM\"（工作日）或 \"sun HH:MM\"（指定星期）。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class JobSpec:
    job_id: str
    spec: str                # "HH:MM" 或 "sun HH:MM"
    executor: str = "default"


def build_job_specs(cfg: dict) -> list[JobSpec]:
    """按配置构建作业清单（唯一事实来源）。"""
    from aiq.pipeline.auto import resolve_intraday_times
    specs: list[JobSpec] = []
    for t in resolve_intraday_times(cfg):
        specs.append(JobSpec(f"intraday_{t.replace(':', '')}", t))
    specs.append(JobSpec("close_summary",
                         str(cfg["push"].get("close_summary_time", "15:05"))))
    specs.append(JobSpec("daily_update",
                         str(cfg["schedule"].get("daily_update", "15:30"))))
    specs.append(JobSpec("retrain_check",
                         str(cfg["schedule"].get("retrain_check", "sun 20:00")),
                         executor="train"))
    # A（2026-08-16）：pe_ttm/ps_ttm（百度源）每周自动回补——M3 每日快照只覆盖
    # pb/换手/市值（口径一致列），pe/ps 此前靠手动跑 fetch_valuation
    specs.append(JobSpec("valuation_backfill",
                         str(cfg["schedule"].get("valuation_backfill", "sun 22:30")),
                         executor="train"))
    return specs
