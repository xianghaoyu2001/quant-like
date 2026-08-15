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


from aiq.pipeline.stages._shared import CycleContext, CycleFatal, Stage
from aiq.pipeline.stages.validate import ValidateStage
from aiq.pipeline.stages.snapshot import SnapshotStage
from aiq.pipeline.stages.universe import UniverseStage
from aiq.pipeline.stages.features import FeatureStage
from aiq.pipeline.stages.ml import MlStage
from aiq.pipeline.stages.news import NewsStage
from aiq.pipeline.stages.agent import AgentStage
from aiq.pipeline.stages.aggregate import AggregateStage
from aiq.pipeline.stages.paper import PaperStage, _breaker_fired_today
from aiq.pipeline.stages.alert import AlertStage
from aiq.pipeline.stages.push import PushStage
from aiq.pipeline.stages.news import _SHALLOW_SYSTEM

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
