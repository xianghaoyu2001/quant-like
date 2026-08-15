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

def _breaker_fired_today(store, today: str) -> bool:
    """组合熔断当日是否已触发（app_state 记录）——单日一次语义。

    减半是日级去风险动作，不是 30 分钟级；回撤未恢复时每周期再减半会把
    仓位磨到零，故当日首次触发后其余周期不再触发。
    """
    row = store.query_one("SELECT v FROM app_state WHERE k='circuit_breaker_date'")
    return bool(row and row["v"] == today)


# ---------------------------------------------------------------------------
# 8. 聚合 → 推荐
# ---------------------------------------------------------------------------
class PaperStage(Stage):
    name = "模拟盘"

    def run(self, ctx: CycleContext) -> None:
        if ctx.dry_run:
            return
        # P（2026-08-04 第一性原理重写，审计 EndToEnd P0-1）：非交易时段门——
        # 旧实现夜间/周末 force 周期用 stale 快照价真实成交（00:18/21:02/22:03
        # 实证：5 笔夜间成交）；交易时段 = 09:15-15:05。时段外周期只产出建议
        # 不成交（回测/模拟盘统一 T+1 开盘语义的方向）。
        from aiq.common.timezone import now as _tz
        _hm = ctx.now.strftime("%H:%M") if ctx.now.tzinfo else _tz().strftime("%H:%M")
        _in_session = "09:15" <= _hm <= "15:05"
        if not _in_session:
            ctx.prog("模拟盘", 92, "非交易时段（09:15-15:05 外），只产建议不成交")
            logger.info("非交易时段 %s，模拟盘跳过成交（仅记录推荐）", _hm)
            return
        ctx.prog("模拟盘", 92, "模拟盘结算与成交")
        try:
            paper = PaperAccount(ctx.store, ctx.cfg)
            # 组合熔断（D 配置）：峰值回撤超阈值 → 当日首次触发时组合减半仓
            # 单日一次（app_state 记录）——减半是日级去风险动作，不是 30 分钟级；
            # 防止回撤未恢复时每周期再减半把仓位磨到零。
            _snap_total = None
            try:
                _px_map: dict[str, float] = {}
                if ctx.snapshot is not None:
                    for _, _r in ctx.snapshot.iterrows():
                        try:
                            _px_map[str(_r["symbol"]).zfill(6)] = float(_r["price"])
                        except (TypeError, ValueError):
                            continue
                _snap_total = paper.broker.cash + paper.broker.market_value(_px_map)
            except Exception as _e:  # noqa: BLE001
                logger.warning("熔断净值计算失败（跳过熔断）: %s", _e)
            if _snap_total:
                from aiq.signals.risk_rules import circuit_breaker_drawdown
                _today = ctx.now.date().isoformat()
                if (not _breaker_fired_today(ctx.store, _today)
                        and circuit_breaker_drawdown(ctx.store, ctx.cfg, _today, _snap_total)):
                    ctx.store.execute(
                        "INSERT OR REPLACE INTO app_state(k,v) VALUES('circuit_breaker_date', ?)",
                        (_today,))
                    half_sells = []
                    for _sym, _pos in paper.broker.positions.items():
                        if _pos.qty <= 0:
                            continue
                        half_sells.append({
                            "symbol": _sym,
                            "action": "sell",
                            "target_qty": max(int(_pos.qty // 2), 1),
                            "ref_price": None,
                            "confidence": 1.0,
                            "final_score": 0.0,
                            "reasons": ["熔断：组合回撤超阈值，减半仓"],
                        })
                    ctx.active_recs = [r for r in ctx.active_recs
                                       if r["action"] != "sell"] + half_sells
                    ctx.prog("模拟盘", 90, "熔断减半")
            paper.settle(ctx.now.date().isoformat())
            for r in ctx.active_recs:
                r["ts"] = ctx.now.isoformat()
            # 实时撮合约束：由快照推导今日涨跌停价（昨收×(1±幅度)）
            st_syms = {r["symbol"] for r in ctx.store.query(
                "SELECT symbol FROM instrument WHERE name LIKE '%ST%'")}
            bar_info: dict[str, BarInfo] = {}
            snap = ctx.snapshot
            if snap is not None:
                for _, r in snap.iterrows():
                    sym = str(r["symbol"]).zfill(6)
                    try:
                        price = float(r["price"])
                    except (TypeError, ValueError):
                        continue
                    if not price:
                        continue
                    try:
                        chg = float(r["change_pct"])
                    except (TypeError, ValueError):
                        chg = None
                    suspended = chg is None or (
                        chg == 0.0 and pd.notna(r.get("volume"))
                        and float(r["volume"] or 0) <= 0)
                    ratio = 0.05 if sym in st_syms else price_limit_ratio(sym)
                    prev = price / (1 + chg / 100.0) if chg is not None and chg > -100 else None
                    bar_info[sym] = BarInfo(
                        open=price, suspended=suspended,
                        limit_up=round(prev * (1 + ratio), 2) if prev and not suspended else None,
                        limit_down=round(prev * (1 - ratio), 2) if prev and not suspended else None)
            executed = execute_recommendations(paper, ctx.active_recs, snap, ctx.cycle_id,
                                               bar_info=bar_info)
            px = {}
            if snap is not None:
                for _, r in snap.iterrows():
                    try:
                        px[str(r["symbol"]).zfill(6)] = float(r["price"])
                    except (TypeError, ValueError):
                        continue
            paper.mark_to_market(px, ctx.now.isoformat())
            logger.info("模拟盘成交 %d 笔", len(executed))
        except Exception as e:  # noqa: BLE001
            logger.warning("模拟盘失败: %s", e)


# ---------------------------------------------------------------------------
# 10. 盘中异动告警（持仓跌幅）
# ---------------------------------------------------------------------------
