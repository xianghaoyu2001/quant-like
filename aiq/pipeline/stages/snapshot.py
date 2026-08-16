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
from aiq.common.net import run_with_deadline
from aiq.pipeline.stages._shared import CycleContext, CycleFatal, Stage

logger = logging.getLogger(__name__)


class SnapshotStage(Stage):
    name = "行情"
    fatal = True

    def run(self, ctx: CycleContext) -> None:
        snapshot = run_with_deadline(ctx.provider.spot_snapshot, 90,
                                     default=None, desc="行情快照")
        if snapshot is None or snapshot.empty:
            raise CycleFatal("快照为空")
        ctx.store.upsert_snapshot(snapshot.to_dict("records"), ctx.now.isoformat())
        ctx.snapshot = snapshot
        ctx.prog("行情", 5, f"快照完成（{len(snapshot)} 条）")


# ---------------------------------------------------------------------------
# 3. 股票池
# ---------------------------------------------------------------------------
