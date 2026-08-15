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

class AgentStage(Stage):
    name = "智能体裁定"

    def run(self, ctx: CycleContext) -> None:
        client = ctx.llm_client
        if client is None:
            if ctx.llm_available:
                logger.info("无 LLM 客户端（未启用），跳过智能体裁定")
            return
        # P（2026-08-05 用户方向修正）：LLM 裁定重新启用——但保持**信息隔离**：
        # LLM 上下文只看新闻/基本面/事件（agents_bridge 无 ML 分字段），单独裁定
        # 后在 AggregateStage 与 ML 排名**汇总**（LLM 高确信 sell → 剔除候选；
        # 高确信 buy → 确认；低确信/hold → ML 排名维持）。不再做旧架构的
        # "LLM 否决/门控 ML 候选"。
        if not ctx.cfg.get("llm", {}).get("agent_chain_enabled", True):
            ctx.agent_verdicts = {}
            logger.info("智能体裁定链已关闭（llm.agent_chain_enabled=false），跳过")
            return
        pool = getattr(ctx, "llm_pool", []) or []
        if not pool:
            return
        concurrency = int(ctx.cfg["llm"].get("agent_concurrency", 3))
        port = get_agent_port(client)
        # 缓存复用：同决策日已裁定过的股票直接读库，跳过 LLM 调用
        reused_rows: list[dict] = []
        try:
            reused_rows = ctx.store.query(
                "SELECT symbol, action, conviction, reasoning, analyst_note, "
                "researcher_note, trader_note, risk_note FROM agent_verdict "
                "WHERE substr(ts,1,10)=?", (ctx.now.date().isoformat(),))
        except Exception as _e:  # noqa: BLE001
            logger.warning("智能体裁定缓存读取失败（降级全量分析）: %s", _e)
        reused = {r["symbol"]: r for r in reused_rows}
        # P（2026-08-04 审计 C1）：买入候选/持仓每周期强制重裁——缓存按"日"复用，
        # 新闻每周期重抓重打分但裁定全天复用（最长 ~15h 旧裁定），新利空/利好
        # 新闻不会触发重新裁定。候选买入股强制新鲜（成本可控：≤10 只 × 周期）；
        # 非候选（浅层池）维持缓存省钱。
        deep_n = int(ctx.cfg["llm"].get("deep_dive_top_n", 5))
        force_fresh = set(ctx.holdings) | set(getattr(ctx, "top_ensured", [])[:deep_n])
        for _s in list(reused):
            if _s in force_fresh:
                del reused[_s]
        by_symbol: dict[str, dict] = {}
        fresh_pool = [sym for sym in pool if sym not in reused]
        # 成本分级：深度池（最终分前 deep_dive_top_n + 持仓）走完整 5 角色链，
        # 浅层池只做单次组合经理裁定（输出同构，聚合层无感）
        top_ensured = getattr(ctx, "top_ensured", [])
        deep_pool = [s for s in fresh_pool
                     if s in ctx.holdings or s in top_ensured[:deep_n]]
        shallow_pool = [s for s in fresh_pool if s not in deep_pool]
        if shallow_pool:
            for sym in shallow_pool:
                try:
                    # LLM 与 ML 分隔离：浅层裁定只给新闻情绪，不接触模型分
                    verdict = _shallow_verdict(client, sym, ctx.news_scores.get(sym))
                except Exception as e:  # noqa: BLE001
                    logger.warning("浅层裁定失败 %s: %s", sym, e)
                    continue
                by_symbol[sym] = verdict
        if deep_pool:
            with ThreadPoolExecutor(max_workers=concurrency) as ex:
                futures = {}
        # P2-4.6 事件上下文（业绩预告/解禁/减持，as-of）
                try:
                    events_map = load_events_asof(ctx.store, ctx.now.date().isoformat(),
                                                  deep_pool)
                except Exception:  # noqa: BLE001
                    events_map = {}
                for rank, sym in enumerate(deep_pool):
                    ctx_c = AnalysisContext(symbol=sym,
                                            bars=ctx.view.bars(sym) if ctx.view else None,
                                            news=ctx.view.news([sym]) if ctx.view else None,
                                            fundamentals=(ctx.view.fundamentals(sym)
                                                          if ctx.view else None),
                                            # 无 ml_score 字段：LLM/ML 分结构性隔离
                                            news_score=ctx.news_scores.get(sym),
                                            extra={"events": events_map.get(sym, {}),
                                                   "_up_to": ctx.now.isoformat()})
                    futures[sym] = ex.submit(run_with_deadline,
                                             lambda c=ctx_c: port.run(c), 240,
                                             default=None, desc=f"智能体 {sym}")
                _done, _total = 0, len(deep_pool)
                for sym in deep_pool:
                    try:
                        verdict = futures[sym].result(timeout=300)
                    except Exception as e:  # noqa: BLE001
                        logger.warning("agent 分析失败 %s: %s", sym, e)
                        continue
                    if verdict is None:
                        continue
                    _done += 1
                    ctx.prog("LLM", 45 + int(30 * _done / max(_total, 1)),
                             f"多智能体辩论 {_done}/{_total}")
                    by_symbol[sym] = {"action": verdict.action,
                                      "conviction": verdict.conviction,
                                      "reasoning": verdict.reasoning,
                                      "agent_notes": verdict.agent_notes or {}}
        verdict_rows: list[dict] = []
        for sym in pool:
            rv = reused.get(sym)
            if rv is not None:
                verdict_rows.append({
                    "cycle_id": ctx.cycle_id, "ts": ctx.now.isoformat(),
                    "symbol": sym, "action": rv["action"],
                    "conviction": rv["conviction"], "reasoning": rv["reasoning"],
                    "analyst_note": rv.get("analyst_note") or "",
                    "researcher_note": rv.get("researcher_note") or "",
                    "trader_note": rv.get("trader_note") or "",
                    "risk_note": rv.get("risk_note") or "",
                    "context": rv.get("context") or "",
                })
                by_symbol[sym] = {"action": rv["action"],
                                  "conviction": rv["conviction"],
                                  "reasoning": rv["reasoning"],
                                  "agent_notes": {}}
                continue
            d = by_symbol.get(sym)
            if not d:
                continue
            notes = d.get("agent_notes", {})
            # 输入上下文快照（价格/新闻含时间戳/基本面摘要/事件）——供面板复盘
            ctx_snap = ""
            try:
                _a = AnalysisContext(symbol=sym,
                                     bars=ctx.view.bars(sym) if ctx.view else None,
                                     news=ctx.view.news([sym]) if ctx.view else None,
                                     fundamentals=(ctx.view.fundamentals(sym)
                                                   if ctx.view else None),
                                     news_score=ctx.news_scores.get(sym),
                                     extra={"_up_to": ctx.now.isoformat()})
                ctx_snap = _fmt_ctx({"symbol": sym, "bars": _a.bars, "news": _a.news,
                                     "fundamentals": _a.fundamentals,
                                     "news_score": _a.news_score, "extra": _a.extra})[:2000]
            except Exception:  # noqa: BLE001
                pass
            verdict_rows.append({
                "cycle_id": ctx.cycle_id, "ts": ctx.now.isoformat(),
                "symbol": sym, "action": d["action"],
                "conviction": d["conviction"], "reasoning": d["reasoning"],
                "analyst_note": notes.get("analyst", ""),
                "researcher_note": notes.get("researcher", ""),
                "trader_note": notes.get("trader", ""),
                "risk_note": notes.get("risk", ""),
                "context": ctx_snap,
            })
        ctx.agent_verdicts = {s: {"action": d["action"], "conviction": d["conviction"],
                                  "reasoning": d["reasoning"]}
                              for s, d in by_symbol.items()}
        n_reused = len(by_symbol) - len(fresh_pool)
        if n_reused:
            logger.info("智能体裁定缓存命中 %d/%d（跳过 LLM 调用）", n_reused, len(pool))
        ctx.prog("LLM", 75, f"智能体裁定完成（{len(by_symbol)} 只）")
        try:
            ctx.store.upsert_agent_verdicts(verdict_rows)
        except Exception as e:  # noqa: BLE001
            logger.warning("裁定落库失败（不影响周期）: %s", e)


def _shallow_verdict(client, symbol: str, news_score) -> dict:
    """浅层裁定：单次组合经理调用，供非深度池股票（省钱）。

    与 5 角色链同纪律：不接触 ML 分（LLM 与模型分隔离，防锚定/回声），
    只基于新闻情绪独立判断。"""
    verdict = client.complete_json(
        _SHALLOW_SYSTEM,
        f"股票 {symbol}：新闻情绪 {news_score if news_score is not None else '无'}（-1 利空 ~ +1 利好）。"
        f"独立判断该股短期多空，给出动作与确信度。")
    action = str(verdict.get("action", "hold"))
    if action not in ("buy", "hold", "sell"):
        action = "hold"
    try:
        conv = float(verdict.get("conviction", 0.5))
    except (TypeError, ValueError):
        conv = 0.5
    conv = min(1.0, max(0.0, conv))
    return {"action": action, "conviction": conv,
            "reasoning": str(verdict.get("reasoning", ""))[:120], "agent_notes": {}}


