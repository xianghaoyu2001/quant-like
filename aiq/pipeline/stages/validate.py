"""周期前校验（交易日/暂停/时段），决定 ctx.skip。

管线总览/阶段顺序/降级语义的唯一权威：aiq.pipeline.stages.__init__。
"""
from __future__ import annotations
import logging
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
