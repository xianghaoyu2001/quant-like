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

from aiq.pipeline.stages._shared import CycleContext, CycleFatal, Stage

logger = logging.getLogger(__name__)

# 单实例运行：跨进程锁在 run_cycle 薄壳中处理（_acquire_cycle_lock）
_stage_thread_lock = threading.Lock()

class FeatureStage(Stage):
    name = "特征"
    fatal = True

    def run(self, ctx: CycleContext) -> None:
        # P（2026-08-05）：asof 用数据末日截断——跨日 force 周期（如 00:30 凌晨）
        # asof=新一天但数据末日是昨天 → 当日切片为空 → "特征计算为空"崩溃。
        # 数据末日之前取 ctx.now，之后回退到末日 15:00（收盘后语义）。
        _mx = ctx.store.query_one("SELECT MAX(trade_date) AS mx FROM daily_bar")
        _max_date = _mx["mx"] if _mx and _mx["mx"] else ctx.now.date().isoformat()
        _asof = ctx.now
        if _asof.date().isoformat() > str(_max_date)[:10]:
            _asof = pd.Timestamp(f"{str(_max_date)[:10]} 15:00")
            logger.info("asof 回退到数据末日 %s（当前 %s 无当日数据）", _asof, ctx.now)
        view = PointInTimeView(ctx.store, _asof, registry.current_data_version(),
                               intraday_snapshot=ctx.snapshot)
        ctx.view = view
        ctx.asof = _asof
        feature_version = registry.gen_feature_version()
        sentiment = load_sentiment_by_date(ctx.store)
        # P：市场状态特征（牛熊 regime；实盘宽度/离散度来自当日快照，as-of）
        from aiq.features.pipeline import build_market_state
        market_state = build_market_state(
            view.market_index("000300"), sentiment_by_date=sentiment,
            snapshot=ctx.snapshot, asof_date=ctx.now.date().isoformat())
        # P（2026-08-13 估值透传）：实盘加载逐日估值（pe/pb/换手/市值）供特征
        # ——否则估值特征列全 NaN，估值因子实盘失效（训练有、推理无 = 分布错位）
        valuation_by_symbol: dict[str, pd.DataFrame] = {}
        try:
            _val = ctx.store.load_valuation_many(
                list(ctx.universe), registry.current_data_version())
            for _sym, _rows in _val.items():
                if _rows:
                    valuation_by_symbol[_sym] = pd.DataFrame(_rows)
        except Exception as _e:  # noqa: BLE001
            logger.warning("估值数据加载失败（估值特征全 NaN）: %s", _e)
        features = compute_features(getattr(ctx, "asof", ctx.now), view, ctx.universe,
                                    feature_version,
                                    sentiment_by_date=sentiment,
                                    industry_map=load_industry_map(ctx.store),
                                    market_state_by_date=market_state,
                                    valuation_by_symbol=valuation_by_symbol)
        if features is None or features.empty:
            raise CycleFatal("特征计算为空")
        ctx.features = features
        ctx.prog("特征", 15, f"特征计算完成（{len(features)} 行）")


# ---------------------------------------------------------------------------
# 5. ML 推理
# ---------------------------------------------------------------------------
