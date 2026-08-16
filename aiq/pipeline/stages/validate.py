"""周期阶段化管线（P0-5）——run_cycle 的拆解实现。

原 cycle.py 是 400+ 行单函数、10 个阶段靠注释分隔、巨型 try/except。
本模块把每个阶段抽为独立 Stage 类：
  - 每阶段独立 try/except 降级（致命阶段抛 CycleFatal 终止周期）；
  - 每阶段独立可测（直接实例化传 fake ctx）；
  - 每阶段可配置跳过（config stages.<name>: false）。
对外 API 不变：run_cycle(now, dry_run, force) 在 cycle.py 保留薄壳。

阶段顺序：校验 → 快照 → 股票池 → 特征 → ML → LLM 池/新闻 → 智能体 → 聚合
→ 模拟盘 → 盘中告警 → 推送。
"""
from __future__ import annotations
import logging
import threading
from aiq.common import calendar as _calendar
from aiq.pipeline.auto import is_paused, resolve_intraday_times
from aiq.pipeline.stages._shared import CycleContext, Stage

logger = logging.getLogger(__name__)


class ValidateStage(Stage):
    name = "校验"

    def run(self, ctx: CycleContext) -> None:
        if not _calendar.is_trade_date(ctx.now.date()):
            ctx.skip = "skip_non_trading"
            ctx.prog("校验", 100, "非交易日，周期跳过", status="skipped")
            return
        if is_paused(ctx.store):
            ctx.skip = "paused"
            ctx.prog("校验", 100, "程序已暂停，周期跳过", status="skipped")
            return
        scheduled_times = resolve_intraday_times(ctx.cfg)
        if (ctx.now.time().strftime("%H:%M") not in scheduled_times
                and not ctx.dry_run and not ctx.force):
            ctx.skip = "skip_off_schedule"
            ctx.prog("校验", 100, "非主周期时间，跳过", status="skipped")
            return


# ---------------------------------------------------------------------------
# 2. 快照
# ---------------------------------------------------------------------------
