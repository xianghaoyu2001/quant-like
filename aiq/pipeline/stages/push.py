"""新信号推送（含 daily 上限 / 去重 / 微信→邮件兜底）。

管线总览/阶段顺序/降级语义的唯一权威：aiq.pipeline.stages.__init__。
"""
from __future__ import annotations
import logging
from aiq.pipeline.stages._shared import CycleContext, Stage

logger = logging.getLogger(__name__)


class PushStage(Stage):
    name = "推送"

    def run(self, ctx: CycleContext) -> None:
        if ctx.dry_run:
            return
        ctx.prog("推送", 95, "微信推送检查")
        # cycle 模块反向依赖本模块（run_stages），_maybe_push 保留局部导入防循环
        from aiq.pipeline.cycle import _maybe_push
        _maybe_push(ctx.store, ctx.cfg, ctx.cycle_id, ctx.now, ctx.active_recs)


# 阶段注册表（顺序敏感）
