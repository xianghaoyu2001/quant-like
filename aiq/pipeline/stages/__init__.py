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

logger = logging.getLogger(__name__)



from aiq.pipeline.stages._shared import CycleContext, CycleFatal, Stage
from aiq.pipeline.stages.validate import ValidateStage
from aiq.pipeline.stages.snapshot import SnapshotStage
from aiq.pipeline.stages.universe import UniverseStage
from aiq.pipeline.stages.features import FeatureStage
from aiq.pipeline.stages.ml import MlStage
from aiq.pipeline.stages.news import NewsStage
from aiq.pipeline.stages.agent import AgentStage
from aiq.pipeline.stages.aggregate import AggregateStage
from aiq.pipeline.stages.paper import PaperStage
# re-export（tests/test_circuit_breaker.py 从包级 import；勿当作未使用删除）
from aiq.pipeline.stages.paper import _breaker_fired_today  # noqa: F401
from aiq.pipeline.stages.alert import AlertStage
from aiq.pipeline.stages.push import PushStage
# re-export（tests/test_llm_ml_isolation.py 从包级 import；勿删除）
from aiq.pipeline.stages.news import _SHALLOW_SYSTEM  # noqa: F401

STAGES: list[Stage] = [
    ValidateStage(),
    SnapshotStage(),
    UniverseStage(),
    FeatureStage(),
    MlStage(),
    NewsStage(),
    AgentStage(),
    AggregateStage(),
    PaperStage(),
    AlertStage(),
    PushStage(),
]


def run_stages(ctx: CycleContext, stages: list[Stage] | None = None) -> None:
    """顺序执行阶段。致命失败 → ctx.status=error 并停止；非致命失败降级继续。"""
    for st in stages or STAGES:
        if ctx.skip:
            break
        try:
            st.run(ctx)
        except CycleFatal as e:
            ctx.status = "error"
            ctx.error = str(e)
            logger.exception("[%s] 致命阶段 %s 失败: %s", ctx.cycle_id, st.name, e)
            break
        except Exception as e:  # noqa: BLE001
            if st.fatal:
                ctx.status = "error"
                ctx.error = str(e)
                logger.exception("[%s] 致命阶段 %s 失败: %s", ctx.cycle_id, st.name, e)
                break
            logger.warning("[%s] 非致命阶段 %s 失败（降级继续）: %s", ctx.cycle_id, st.name, e)
