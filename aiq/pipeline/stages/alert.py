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

from aiq.pipeline.stages._shared import CycleContext, Stage

logger = logging.getLogger(__name__)

# 单实例运行：跨进程锁在 run_cycle 薄壳中处理（_acquire_cycle_lock）
_stage_thread_lock = threading.Lock()

class AlertStage(Stage):
    name = "告警"

    def run(self, ctx: CycleContext) -> None:
        if ctx.dry_run:
            return
        try:
            thr = float(ctx.cfg["push"].get("alert_drop_pct", 3.0))
            if thr <= 0 or ctx.snapshot is None or ctx.snapshot.empty:
                return
            from aiq.notify.weixin_channel import WeixinChannel
            today = ctx.now.strftime("%Y-%m-%d")
            alerts = {r["symbol"] for r in ctx.store.query(
                "SELECT symbol FROM alert_log WHERE ts>=? AND kind='drop'",
                (today,))}
            lines = []
            for _, r in ctx.snapshot.iterrows():
                sym = str(r["symbol"]).zfill(6)
                if sym not in ctx.holdings or sym in alerts:
                    continue
                try:
                    chg = float(r["change_pct"])
                except (TypeError, ValueError):
                    continue
                if chg <= -thr:
                    name = r.get("name", "")
                    lines.append(f"{name}({sym}) 跌 {chg:.1f}%")
                    alerts.add(sym)
                    ctx.store.insert_alert(ctx.now.isoformat(), "drop", sym,
                                           "持仓异动", f"{name} 跌 {chg:.1f}%", "ok")
            if lines:
                title = f"持仓异动 {ctx.now.strftime('%H:%M')}"
                # P（2026-08-11 统一）：微信失败自动邮件兜底（原实现失败静默丢失）
                from aiq.notify.notifier import push_with_fallback
                push_with_fallback(ctx.store, title, "\n".join(lines[:8]))
                logger.info("持仓异动告警推送: %s", "、".join(lines[:8]))
        except Exception as e:  # noqa: BLE001
            logger.warning("盘中告警失败: %s", e)


# ---------------------------------------------------------------------------
# 11. 推送（新信号）
# ---------------------------------------------------------------------------
