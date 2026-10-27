"""股票池构建（板块/ST/价格/市值过滤 + 持仓强制入池）。

管线总览/阶段顺序/降级语义的唯一权威：aiq.pipeline.stages.__init__。
"""
from __future__ import annotations
import logging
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
