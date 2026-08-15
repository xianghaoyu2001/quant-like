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
                                    holdings_rebalance_sell)

from aiq.pipeline.stages._shared import CycleContext, Stage

logger = logging.getLogger(__name__)

# 单实例运行：跨进程锁在 run_cycle 薄壳中处理（_acquire_cycle_lock）
_stage_thread_lock = threading.Lock()

class AggregateStage(Stage):
    name = "聚合"
    fatal = True

    def run(self, ctx: CycleContext) -> None:
        # P（2026-08-09 同构重构）：决策链（regime/动量加成/combine/冷却/超跌/
        # 趋势/利空/LLM/空仓门/科创上限）单一来源 = aiq.signals.decision。
        # build_decision_chain——回放回测与实盘共享同一决策链（方法论修复）。
        holdings_set = {p["symbol"] for p in ctx.store.query("SELECT symbol FROM paper_position")}
        ctx.holdings = holdings_set
        ctx.recs, ctx.regime = build_decision_chain(
            ctx.cfg, ctx.predictions, ctx.features, ctx.news_scores,
            ctx.agent_verdicts, holdings_set,
            index_bars=(ctx.view.market_index("000300")
                        if ctx.view is not None else None),
            snapshot=ctx.snapshot, store=ctx.store, now=ctx.now,
            cycle_id=ctx.cycle_id,
              persist_regime=not ctx.dry_run,
            bars_provider=(lambda syms: ctx.view.bars_bulk_map(list(syms))
                           if ctx.view is not None else None))
        rp = regime_params(ctx.cfg, ctx.regime)
        recs = ctx.recs
        # P0-4 持仓生命周期规则（时间止损/成本止损/移动止盈/MA/事件）——
        # 实盘侧保留（回测侧由 backtest.engine 风控钩子替代，见 plan 0.3）
        rules_cfg = dict(ctx.cfg.get("risk_rules", {}))
        # P：regime 参数覆盖（牛市放宽移动止盈让利润奔跑 / 熊市收紧 + 限持仓数）
        rules_cfg["trailing_stop_pct"] = rp["trailing_stop_pct"]
        rules_cfg["max_positions"] = rp["max_positions"]
        if rules_cfg.get("enabled", True):
            meta = _holdings_meta(ctx.store, ctx.snapshot)
            bars_lookup = {}
            if ctx.view is not None:
                try:
                    bars_lookup = ctx.view.bars_bulk_map(sorted(holdings_set))
                except Exception:  # noqa: BLE001
                    bars_lookup = {}
            recs = apply_risk_rules(recs, meta, bars_lookup, ctx.news_scores,
                                    rules_cfg, ctx.now.date().isoformat())
            # P（2026-08-11 持仓替换）：实盘补齐回测引擎的 TopkDropout 语义——
            # 持仓不在 top5 且分低于新买最低分 → 卖（不卖高买低）。此前
            # holding_risk_sell 未接线，满仓后组合锁死（回测 +30% vs 实盘 0 换手
            # 的分叉根源）。顺序：风控卖出 → 替换卖出 → 组合上限。
            _sig = ctx.cfg.get("signals", {})
            if bool(_sig.get("holdings_rebalance", True)):
                # P（2026-08-11 用户指出）：实盘 30 分钟周期 vs 回测 5 日调仓
                # ——当日已替换过则跳过（防高频换手；频率对齐回测语义）
                _today0 = ctx.now.strftime("%Y-%m-%d")
                _rebalanced = ctx.store.query_one(
                    "SELECT COUNT(*) c FROM signal WHERE ts>=? AND reasons LIKE '%持仓替换%'",
                    (f"{_today0} 00:00:00",))
                if not _rebalanced or int(_rebalanced.get("c") or 0) == 0:
                    recs = holdings_rebalance_sell(recs, ctx.predictions,
                                                   holdings_set,
                                                   top_k=int(_sig.get("top_k_recommend", 5)))
            try:
                ind_map = load_industry_map(ctx.store)
            except Exception:  # noqa: BLE001
                ind_map = None
            recs = enforce_portfolio_caps(recs, meta, ind_map, rules_cfg)
        # P（2026-08-04 第一性原理重写）：删除 RL veto 层——审计 R8：RL 训练在
        sig = ctx.cfg.get("signals", {})
        ctx.recs = recs
        ctx.prog("聚合", 85, f"信号聚合 + 风险规则 + RL 仓位建议（regime={ctx.regime}）")
        # 落库 signal / recommendation（dry_run 诊断路径跳过，见下）
        cycle_id = ctx.cycle_id
        now_iso = ctx.now.isoformat()
        if not ctx.dry_run:
            ctx.store.executemany(
                "INSERT INTO signal(cycle_id, ts, symbol, ml_score, news_score, "
                "final_score, action, confidence, is_candidate, raw_score, reasons) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                [(cycle_id, now_iso, r["symbol"],
                  # P（2026-08-11 用户指出）：ml_score 落库存真实模型分——
                  # 原存 combine 池内归一化分（池外全 0.5——面板显示无区分度，
                  # 用户误判"高分没进 LLM"）；真实分在 raw_score（全市场有值）
                  r.get("raw_score", r.get("ml_score")), r.get("news_score"),
                  r["final_score"], r["action"], r.get("confidence"),
                  int(bool(r.get("is_candidate"))), r.get("raw_score"),
                  "；".join(str(x) for x in (r.get("reasons") or []))[:500] or None)
                 for r in recs])
        active_recs = [r for r in recs if r["action"] in ("buy", "sell")]
        ctx.active_recs = active_recs
        ctx.n_recs = len(active_recs)
        paper_capital = float(ctx.cfg["paper"]["initial_capital"])
        position_frac = rp["position_frac"]
        max_frac = rp["max_frac"]
        # P：熊市宽度缩仓——当日上涨占比 <40% 时基础仓位再减半（6-7 月市场特征）
        # （breadth 在决策链内计算，此处从快照重算——仅用于仓位减半，非决策）
        breadth = None
        if ctx.snapshot is not None and not ctx.snapshot.empty:
            _chg = pd.to_numeric(ctx.snapshot.get("change_pct"), errors="coerce").dropna()
            if len(_chg) > 10:
                breadth = float((_chg > 0).mean())
        if (sig.get("bear_width_halving", True) and ctx.regime == "bear"
                and breadth is not None and breadth < 0.40):
            position_frac *= 0.5
        snap = ctx.snapshot
        for r in active_recs:
            price = None
            tq = None
            if snap is not None:
                m = snap["symbol"] == r["symbol"]
                if m.any():
                    price = float(snap.loc[m, "price"].iloc[0])
            if r["action"] == "buy" and price:
                # P（2026-08-12）：RL 已删除——目标数量按 regime 基础仓位
                frac = min(max(position_frac, 0.01), max_frac)
                tq = round_buy_qty(r["symbol"], paper_capital * frac / price)
            elif r["action"] == "sell":
                tq = 0
            # P（2026-08-04 三路审计 H2）：tq 写回内存 rec——原来只插库不回传，
            # 执行器 rec.get("target_qty") 恒 None → 回退 5% 默认预算。
            r["target_qty"] = tq
            # P（2026-08-07 HuntPipeline #5）：dry_run（replay_today_decision 诊断
            # 路径）不写 recommendation——原实现回放 sell 行写入后触发实盘 24h
            # 卖出冷却（'SELECT symbol FROM recommendation WHERE action='sell''），
            # 诊断干扰实盘决策。signal 表同理跳过。
            if ctx.dry_run:
                continue
            ctx.store.execute(
                "INSERT INTO recommendation(cycle_id, ts, symbol, action, ref_price, target_qty, "
                "confidence, reasons_json, pushed_flag) VALUES(?,?,?,?,?,?,?,?,0)",
                (cycle_id, now_iso, r["symbol"], r["action"], price, tq,
                 r.get("confidence"), json.dumps(r.get("reasons", []), ensure_ascii=False)))


def _holdings_meta(store: SqliteStore, snapshot: pd.DataFrame | None) -> dict[str, dict]:
    """持仓元信息（buy_date/avg_cost/last_price/peak_price）供风险规则使用。"""
    meta: dict[str, dict] = {}
    rows = store.query("SELECT symbol, qty, avg_cost, buy_date, peak_price, last_price "
                       "FROM paper_position")
    px: dict[str, float] = {}
    if snapshot is not None and not snapshot.empty:
        for _, r in snapshot.iterrows():
            try:
                px[str(r["symbol"]).zfill(6)] = float(r["price"])
            except (TypeError, ValueError):
                continue
    for p in rows:
        sym = str(p["symbol"]).zfill(6)
        last = px.get(sym) or p.get("last_price") or p.get("avg_cost")
        meta[sym] = {"buy_date": p.get("buy_date"), "avg_cost": p.get("avg_cost"),
                     "last_price": last, "peak_price": p.get("peak_price") or last,
                     "qty": int(p.get("qty") or 0)}  # P：行业占比按市值计算需要股数
    return meta


# ---------------------------------------------------------------------------
# 9. 模拟盘
# ---------------------------------------------------------------------------
