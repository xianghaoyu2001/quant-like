"""阶段化管线共享件：CycleContext / CycleFatal / Stage 基类。

各阶段实现在同目录独立模块（ml/news/agent/aggregate/paper/alert/push 等），
编排入口 run_stages 见 __init__.py。fatal=True 的阶段抛 CycleFatal 终止周期，
其余阶段异常降级继续（tests/test_stage_fatal.py 锁定该语义）。
"""
from __future__ import annotations
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable
import pandas as pd
from aiq.data.point_in_time import PointInTimeView
from aiq.data.provider import DataProvider
from aiq.data.sqlite_store import SqliteStore
from aiq.llm.deepseek_client import DeepSeekClient

logger = logging.getLogger(__name__)


class CycleFatal(Exception):
    """致命阶段失败：终止周期并记录 error（快照空/股票池空/特征空/聚合失败等）。"""


@dataclass
class CycleContext:
    """阶段间共享上下文。"""
    cfg: dict
    store: SqliteStore
    provider: DataProvider
    now: datetime
    cycle_id: str
    dry_run: bool
    force: bool
    prog: Callable[[str, int, str, str, str | None], None]
    # 阶段产物
    snapshot: pd.DataFrame | None = None
    # 2026-10-26 审计 P1-7：快照**采集时刻**（ISO 串）。旧实现只把 ts 写进 DB 的
    # realtime_snapshot 表，内存 DataFrame 里没有 ts 列 → 报价新鲜度检查无从下手。
    snapshot_ts: str | None = None
    universe: list[str] = field(default_factory=list)
    view: PointInTimeView | None = None
    features: pd.DataFrame | None = None
    predictions: dict[str, float] = field(default_factory=dict)
    model_version: str = "none"
    news_scores: dict[str, float] = field(default_factory=dict)
    agent_verdicts: dict[str, dict] = field(default_factory=dict)
    recs: list[dict] = field(default_factory=list)
    holdings: set[str] = field(default_factory=set)
    active_recs: list[dict] = field(default_factory=list)
    llm_client: DeepSeekClient | None = None
    llm_available: bool = True
    llm_degraded_reason: str = ""
    skip: str = ""          # skip_non_trading / paused / skip_off_schedule / skip_overlap
    status: str = "ok"
    error: str | None = None
    n_universe: int = 0
    n_recs: int = 0
    regime: str = "neutral"  # P（审计 C10）：AggregateStage 检测结果，趋势过滤 bear 分支依赖
    # 板块双轨（2026-10-22）：子上下文标出自己属于哪个轨。legacy 单轨模式下为
    # "legacy"，下游（模拟盘账户/写库/推送标题）据此隔离，无需 if 分叉。
    profile: str = "legacy"
    profile_label: str = "全部A股"


class Stage:
    name = "stage"
    fatal = False  # True 时失败抛 CycleFatal；False 时降级继续

    def run(self, ctx: CycleContext) -> None:
        raise NotImplementedError


def ctx_profile(ctx) -> str:
    """取上下文的轨名，缺省 legacy。

    为什么不用 `ctx.profile` 直读：单元测试普遍用简单 fake 对象（
    `SimpleNamespace`/自建 dataclass）当 ctx，没有 profile 字段；直读会抛
    AttributeError，而 `PaperStage`/`AggregateStage` 外层是宽泛 try/except →
    **异常被静默吞掉**（2026-10-23 实测：熔断测试因此一条 sell 都不产生）。
    """
    return str(getattr(ctx, "profile", "legacy") or "legacy")


# ---------------------------------------------------------------------------
# 1. 校验
