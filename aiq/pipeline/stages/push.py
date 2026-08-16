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
