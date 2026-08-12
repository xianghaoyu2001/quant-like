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

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import numpy as np
import pandas as pd

from aiq.backtest.broker import BarInfo, round_buy_qty
from aiq.common import calendar as _calendar
from aiq.common.constants import price_limit_ratio
from aiq.common.net import run_with_deadline
from aiq.common.timezone import now as now_cn
from aiq.config import load_config
from aiq.data.events import load_events_asof
from aiq.data.industry import load_industry_map
from aiq.data.point_in_time import PointInTimeView
from aiq.data.provider import DataProvider
from aiq.data.sqlite_store import SqliteStore
from aiq.data.universe import build_universe
from aiq.features.pipeline import load_sentiment_by_date, compute_features
from aiq.llm.agents_bridge import AnalysisContext, get_agent_port
from aiq.llm.agents_local import _fmt_ctx
from aiq.llm.cost import make_tracker, over_budget
from aiq.llm.deepseek_client import DeepSeekClient
from aiq.llm.sentiment import aggregate_symbol_score, score_news_sentiment
from aiq.ml import registry
from aiq.ml.lgb_model import predict as lgb_predict
from aiq.notify.weixin_channel import WeixinChannel
from aiq.paper.account import PaperAccount
from aiq.paper.live import execute_recommendations
from aiq.pipeline.auto import is_paused, resolve_intraday_times
from aiq.signals.decision import build_decision_chain
from aiq.signals.regime import regime_params
from aiq.signals.risk_rules import (apply_risk_rules, enforce_portfolio_caps,
                                    holding_risk_sell, holdings_rebalance_sell)

logger = logging.getLogger(__name__)

# 单实例运行：跨进程锁在 run_cycle 薄壳中处理（_acquire_cycle_lock）
_stage_thread_lock = threading.Lock()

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


class Stage:
    name = "stage"
    fatal = False  # True 时失败抛 CycleFatal；False 时降级继续

    def run(self, ctx: CycleContext) -> None:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 1. 校验
