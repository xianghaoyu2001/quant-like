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
from aiq.data.universe import build_universe
from aiq.pipeline.stages._shared import CycleContext, CycleFatal, Stage

logger = logging.getLogger(__name__)


class UniverseStage(Stage):
    name = "股票池"
    fatal = True

    def run(self, ctx: CycleContext) -> None:
        universe = build_universe(ctx.snapshot, ctx.cfg)
        if not universe:
            raise CycleFatal("股票池为空")
        # P（2026-08-16 持仓强制入池）：universe 过滤（价格/市值越界、快照缺列）
        # 会把持仓剔出打分集——8-14 实证 5/8 持仓无预测分（收盘总结邮件
        # "无模型分"、持仓替换比较失明）。持仓必须始终有模型分。
        try:
            held = {str(r["symbol"]) for r in ctx.store.query(
                "SELECT symbol FROM paper_position WHERE qty>0")}
            _missing = held - set(universe)
            if _missing:
                universe = sorted(set(universe) | held)
                logger.info("[%s] 持仓 %d 只被过滤池剔除，强制并入：%s",
                            ctx.cycle_id, len(_missing), ",".join(sorted(_missing))[:80])
        except Exception as e:  # noqa: BLE001
            logger.warning("持仓并池检查失败（不影响周期）: %s", e)
        ctx.universe = universe
        ctx.n_universe = len(universe)
        logger.info("[%s] 股票池 %d 只", ctx.cycle_id, ctx.n_universe)
        ctx.prog("股票池", 8, f"股票池 {ctx.n_universe} 只")


# ---------------------------------------------------------------------------
# 4. 特征（as-of 视图）
# ---------------------------------------------------------------------------
