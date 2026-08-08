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
from aiq.signals.aggregator import combine, rank_normalize
from aiq.signals.risk_rules import (apply_risk_rules, enforce_portfolio_caps,
                                    holding_risk_sell)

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
    rl_weights: dict[str, float] = field(default_factory=dict)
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
# ---------------------------------------------------------------------------
class ValidateStage(Stage):
    name = "校验"

    def run(self, ctx: CycleContext) -> None:
        if not _calendar.is_trade_date(ctx.now.date()):
            ctx.skip = "skip_non_trading"
            ctx.prog("校验", 100, "非交易日，周期跳过", status="skipped")
            return
        if is_paused(ctx.store):
            ctx.skip = "paused"
            ctx.prog("校验", 100, "程序已暂停，周期跳过", status="skipped")
            return
        scheduled_times = resolve_intraday_times(ctx.cfg)
        if (ctx.now.time().strftime("%H:%M") not in scheduled_times
                and not ctx.dry_run and not ctx.force):
            ctx.skip = "skip_off_schedule"
            ctx.prog("校验", 100, "非主周期时间，跳过", status="skipped")
            return


# ---------------------------------------------------------------------------
# 2. 快照
# ---------------------------------------------------------------------------
class SnapshotStage(Stage):
    name = "行情"
    fatal = True

    def run(self, ctx: CycleContext) -> None:
        snapshot = run_with_deadline(ctx.provider.spot_snapshot, 90,
                                     default=None, desc="行情快照")
        if snapshot is None or snapshot.empty:
            raise CycleFatal("快照为空")
        ctx.store.upsert_snapshot(snapshot.to_dict("records"), ctx.now.isoformat())
        ctx.snapshot = snapshot
        ctx.prog("行情", 5, f"快照完成（{len(snapshot)} 条）")


# ---------------------------------------------------------------------------
# 3. 股票池
# ---------------------------------------------------------------------------
class UniverseStage(Stage):
    name = "股票池"
    fatal = True

    def run(self, ctx: CycleContext) -> None:
        universe = build_universe(ctx.snapshot, ctx.cfg)
        if not universe:
            raise CycleFatal("股票池为空")
        ctx.universe = universe
        ctx.n_universe = len(universe)
        logger.info("[%s] 股票池 %d 只", ctx.cycle_id, ctx.n_universe)
        ctx.prog("股票池", 8, f"股票池 {ctx.n_universe} 只")


# ---------------------------------------------------------------------------
# 4. 特征（as-of 视图）
# ---------------------------------------------------------------------------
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
        features = compute_features(getattr(ctx, "asof", ctx.now), view, ctx.universe,
                                    feature_version,
                                    sentiment_by_date=sentiment,
                                    industry_map=load_industry_map(ctx.store),
                                    market_state_by_date=market_state)
        if features is None or features.empty:
            raise CycleFatal("特征计算为空")
        ctx.features = features
        ctx.prog("特征", 15, f"特征计算完成（{len(features)} 行）")


# ---------------------------------------------------------------------------
# 5. ML 推理
# ---------------------------------------------------------------------------
class MlStage(Stage):
    name = "ML 推理"

    def run(self, ctx: CycleContext) -> None:
        latest = ctx.store.latest_model("lgb")
        model_path = None
        if latest:
            model_path = registry.resolve_model_path(latest["path"],
                                                     ctx.cfg["paths"]["data_dir"])
            ctx.model_version = latest["model_version"]
        # P（2026-08-07 HuntPipeline #6）：模型缺失/特征为空是系统性故障——
        # 旧实现静默降级（predictions 空）→ 聚合层无候选 → 风控规则只遍历
        # recs → 持仓止损整体失明且周期报 ok 无告警。显式致命，让调度器/
        # 告警可见，阻止"正常空转"。
        if not model_path or ctx.features is None or ctx.features.empty:
            raise CycleFatal(
                "无可用模型或特征为空：ML 推理不可用（持仓风控将失明），拒绝继续周期")
        # P（2026-08-07 混合推理）：cfg.ml.ensemble = [版本号...] 时多模型
        # rank-normalize 平均（predict_ensemble；被质量门拒但文件保留的模型
        # 也可列出）。回放/walk-forward 保持单模型演进语义，仅实盘周期用。
        from pathlib import Path as _Path
        ens = [str(v) for v in (ctx.cfg.get("ml", {}).get("ensemble") or []) if v]
        if ens:
            paths = []
            _dd = _Path(ctx.cfg["paths"]["data_dir"]) / "models"
            for _ver in ens:
                _row = ctx.store.query_one(
                    "SELECT path FROM model_registry WHERE model_version=? AND kind='lgb'",
                    (_ver,))
                _p = None
                if _row:
                    _p = registry.resolve_model_path(_row["path"],
                                                     ctx.cfg["paths"]["data_dir"])
                if not _p or not _Path(_p).exists():
                    _cand = _dd / f"lgb_{_ver}.joblib"
                    _p = str(_cand) if _cand.exists() else None
                if _p:
                    paths.append(_p)
            if len(paths) >= 1:
                from aiq.ml.lgb_model import predict_ensemble
                scores = predict_ensemble(paths, ctx.features)
            else:
                raise CycleFatal(f"ensemble 配置 {ens} 无法解析任何模型文件")
        else:
            try:
                scores = lgb_predict(model_path, ctx.features)
            except Exception as e:  # noqa: BLE001
                raise CycleFatal(f"ML 推理失败（模型文件损坏/列缺失）: {e}") from e
        # P（2026-08-08）：动量加成（f_momentum_20_60 blend）移到 AggregateStage
        # （regime 在该阶段才检测，权重需按 regime 取值）；此处保持纯模型分，
        # raw_score 语义不变（绝对守卫依赖它）。
        ctx.predictions = dict(zip(ctx.features["symbol"], scores))
        if ens:
            ctx.prog("ML 推理", 25,
                     f"集成预测完成（{len(paths)} 模型，{len(ctx.predictions)} 只）")
        else:
            ctx.prog("ML 推理", 25, f"LightGBM 预测完成（{len(ctx.predictions)} 只）")
        # 预测落库（记录真实模型版本，可追溯）
        ctx.store.save_prediction(
            [{"symbol": s, "date": d, "prob_buy": None,
              "score": float(sc), "rank": 0}
             for s, d, sc in zip(ctx.features["symbol"],
                                 ctx.features["date"], scores)],
            model_version=ctx.model_version, ts=ctx.now.isoformat())
        # P（2026-08-07 HuntPipeline #4）：top_ensured 接线——AgentStage 的
        # 深度池（完整 5 角色链）依赖 ctx.top_ensured 但此前从未赋值（恒空，
        # deep_dive_top_n 配置静默失效）。预测分 top-N 作为候选排序的近似
        # （聚合最终排序在 AgentStage 之后），供深度裁定池使用。
        deep_n = int(ctx.cfg.get("llm", {}).get("deep_dive_top_n", 5))
        ordered = sorted(ctx.predictions.items(), key=lambda kv: kv[1], reverse=True)
        ctx.top_ensured = [s for s, _ in ordered[:deep_n]]


# ---------------------------------------------------------------------------
# 6. LLM 候选池 + 新闻情绪（预算熔断 + 缓存复用）
# ---------------------------------------------------------------------------
_SHALLOW_SYSTEM = ("你是A股组合经理。基于新闻情绪与公开信息快速裁定："
                   "输出严格 JSON {\"action\": \"buy\"|\"hold\"|\"sell\", "
                   "\"conviction\": <float 0到1>, \"reasoning\": \"<一句话中文理由>\"}。"
                   "只输出 JSON。")


def _board(sym: str) -> str:
    if sym.startswith(("688", "689")):
        return "688"
    if sym.startswith(("300", "301", "302")):
        return "300"
    return "main"


class NewsStage(Stage):
    name = "新闻情绪"

    def run(self, ctx: CycleContext) -> None:
        sig = ctx.cfg.get("signals", {})
        # P（2026-08-04 第一性原理重写）：候选池 = ML 排名单一来源——删除
        # ensure_top_k/recs_proto 预聚合（LLM 池=买入池三层耦合，任一层退化
        # 归零整条链，审计 SignalPipeline R5）。池仅用于新闻情绪打分覆盖。
        top_n = int(ctx.cfg["llm"]["analysis_top_n"])
        pool = [s for s, _ in sorted(ctx.predictions.items(),
                                     key=lambda kv: (kv[1], kv[0]), reverse=True)][:top_n]
        holdings = {p["symbol"] for p in ctx.store.query("SELECT symbol FROM paper_position")}
        ctx.holdings = holdings
        pool = list(dict.fromkeys(pool + sorted(holdings)))
        cap = ctx.cfg["universe"]["top_n_candidates"] + len(holdings)
        if len(pool) > cap:
            pool = pool[:cap]
        ctx.llm_pool = pool  # type: ignore[attr-defined]

        if not ctx.cfg["llm"].get("enabled", True):
            ctx.llm_available = False
            ctx.llm_degraded_reason = "llm.enabled=false"
            return
        # P1 预算熔断：当日 LLM 花费超预算 → 跳过新闻与智能体（降级纯 ML）
        if over_budget(ctx.cfg, ctx.store):
            ctx.llm_available = False
            ctx.llm_degraded_reason = "当日 LLM 预算已用尽"
            logger.warning("[%s] %s，降级纯 ML", ctx.cycle_id, ctx.llm_degraded_reason)
            return
        try:
            client = DeepSeekClient(ctx.cfg["llm"]["base_url"], ctx.cfg["llm"]["model"],
                                    thinking_mode=ctx.cfg["llm"]["thinking_mode"],
                                    timeout_s=ctx.cfg["llm"]["timeout_s"],
                                    max_retries=ctx.cfg["llm"]["max_retries"])
            ctx.llm_client = client
            tracker = make_tracker(ctx.cfg, ctx.store)
            client.usage_hook = tracker.hook
            # 新闻（as-of 过滤后）+ 情绪 —— 抓取并行（网络 IO 为主）
            concurrency = int(ctx.cfg["llm"].get("agent_concurrency", 3))
            news_rows: list[dict] = []
            with ThreadPoolExecutor(max_workers=concurrency) as ex:
                futures = {sym: ex.submit(run_with_deadline,
                                          lambda s=sym: ctx.provider.news(s), 15,
                                          default=None, desc=f"新闻 {sym}")
                           for sym in pool}
                for sym in pool:
                    try:
                        ndf = futures[sym].result(timeout=30)
                        if ndf is not None and not ndf.empty:
                            news_rows.extend(ndf.to_dict("records"))
                    except Exception as e:  # noqa: BLE001
                        logger.warning("新闻获取失败 %s: %s", sym, e)
            ctx.store.upsert_news(news_rows)
            news_view = ctx.view.news(pool) if ctx.view is not None else pd.DataFrame()
            if not news_view.empty:
                # 先读缓存（任一版本最近结果），未命中的新闻才调 LLM
                cached: dict[int, dict] = {}
                news_ids = [int(v) for v in news_view["news_id"].tolist()]
                try:
                    cached = ctx.store.load_sentiment(news_ids)
                except Exception as _e:  # noqa: BLE001
                    logger.warning("情绪缓存读取失败，回退全量打分: %s", _e)
                cached_ids = set(int(k) for k in cached)
                to_score = news_view[~news_view["news_id"].isin(cached_ids)]
                fresh: dict[int, dict] = {}
                if not to_score.empty:
                    fresh = score_news_sentiment(client, to_score,
                                                 concurrency=concurrency)
                    try:
                        sent_version = registry.gen_version("sent")
                        ctx.store.upsert_sentiment([
                            {"news_id": nid, "model_version": sent_version,
                             "label": d.get("label"), "score": d.get("score"),
                             "reason": d.get("reason")}
                            for nid, d in fresh.items()])
                    except Exception as _e:  # noqa: BLE001
                        logger.warning("情绪落库失败（不影响周期）: %s", _e)
                sentiment = {**cached, **fresh}
                for sym in pool:
                    agg = aggregate_symbol_score(sentiment, news_view, sym)
                    if agg:
                        ctx.news_scores[sym] = agg[0]
        except Exception as e:  # noqa: BLE001
            ctx.llm_available = False
            ctx.llm_degraded_reason = f"新闻情绪阶段失败: {e}"
            logger.warning("新闻情绪阶段失败，降级纯 ML: %s", e)
        ctx.prog("LLM", 30, "新闻情绪抓取完成" if ctx.news_scores else "新闻情绪不可用")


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


# ---------------------------------------------------------------------------
# 7. RL 仓位建议
# ---------------------------------------------------------------------------
def _rl_advise(cfg: dict, store: SqliteStore, recs: list[dict],
               snapshot: pd.DataFrame) -> dict[str, float]:
    """RL 仓位建议（P 重写：单点实现 = aiq.rl.inference.rl_target_weights，
    与 eval_rl_oos 共用，obs 协议版本化——不再有第二份 obs 构造逻辑）。"""
    from aiq.rl.inference import rl_target_weights
    return rl_target_weights(cfg, store, recs, snapshot)


def _breaker_fired_today(store, today: str) -> bool:
    """组合熔断当日是否已触发（app_state 记录）——单日一次语义。

    减半是日级去风险动作，不是 30 分钟级；回撤未恢复时每周期再减半会把
    仓位磨到零，故当日首次触发后其余周期不再触发。
    """
    row = store.query_one("SELECT v FROM app_state WHERE k='circuit_breaker_date'")
    return bool(row and row["v"] == today)


# ---------------------------------------------------------------------------
# 买入趋势过滤（regime/通过率自适应）——从 AggregateStage 内联块提取（仅搬移）
# ---------------------------------------------------------------------------
def _adaptive_trend_filter(recs: list[dict],
                           bars_map: dict[str, pd.DataFrame | None],
                           regime: str | None = None,
                           pass_rate_threshold: float = 0.15) -> list[dict]:
    """买入趋势过滤：close>MA20 且 MA20>MA60（多头排列）才保留买入。

    原实现牛熊通用：极端熊市全市场通过率仅 8.3%，唯二候选全被转 hold →
    系统只卖不买死锁。改为：bear 或全市场通过率 < pass_rate_threshold 时视为
    极端行情，跳过趋势过滤（模型信号优先，防死锁）；否则保持原条件。
    行为与内联实现逐行一致（提取仅搬移）；原地修改 recs 并返回。
    """
    buys = [r for r in recs if r["action"] == "buy"]
    if not buys:
        return recs
    trend_ok = 0
    trend_n = 0
    for _s, _b in bars_map.items():
        if _b is None or len(_b) < 61:
            continue
        _c = _b["close"].astype(float)
        _ma20 = _c.rolling(20).mean().iloc[-1]
        _ma60 = _c.rolling(60).mean().iloc[-1]
        trend_n += 1
        if _c.iloc[-1] > _ma20 and _ma20 > _ma60:
            trend_ok += 1
    pass_rate = trend_ok / trend_n if trend_n else 0.0
    if (regime or "") == "bear" or pass_rate < pass_rate_threshold:
        logger.info("趋势过滤跳过：regime=%s 全市场通过率 %.0f%%（极端行情防死锁）",
                    regime or "", pass_rate * 100)
        return recs
    for r in buys:
        b = bars_map.get(r["symbol"])
        if b is None or len(b) < 61:
            continue
        c = b["close"].astype(float)
        ma20 = c.rolling(20).mean().iloc[-1]
        ma60 = c.rolling(60).mean().iloc[-1]
        if not (c.iloc[-1] > ma20 and ma20 > ma60):
            r["action"] = "hold"
            r["reasons"].append(
                f"趋势过滤：未站上 MA20/MA60（{c.iloc[-1]:.2f} vs {ma20:.2f}/{ma60:.2f}）")
    return recs


# ---------------------------------------------------------------------------
# 8. 聚合 → 推荐
# ---------------------------------------------------------------------------
class AggregateStage(Stage):
    name = "聚合"
    fatal = True

    def run(self, ctx: CycleContext) -> None:
        sig = ctx.cfg.get("signals", {})
        w_ml = float(sig.get("w_ml", 0.45))
        w_news = float(sig.get("w_news", 0.30))
        w_agent = float(sig.get("w_agent", 0.25))
        # P1-2.7 自动校准权重优先（app_state 有记录时覆盖 config 默认）
        if sig.get("weight_calibrate_auto", True):
            try:
                from aiq.signals.calibrate import current_weights
                cw = current_weights(ctx.store)
                if cw and len(cw) >= 2:
                    w_ml = float(cw.get("ml_score", w_ml))
                    w_news = float(cw.get("news_score", w_news))
                    w_agent = float(cw.get("agent_sig", w_agent))
                    logger.info("采用自动校准权重: ml=%.3f news=%.3f agent=%.3f",
                                w_ml, w_news, w_agent)
            except Exception as e:  # noqa: BLE001
                logger.warning("读取自动校准权重失败（用配置默认）: %s", e)
        buy_thr = float(sig.get("buy_threshold", 0.65))
        sell_thr = float(sig.get("sell_threshold", 0.35))
        board_map = {s: _board(s) for s in ctx.predictions}
        holdings_set = {p["symbol"] for p in ctx.store.query("SELECT symbol FROM paper_position")}
        ctx.holdings = holdings_set
        # ---- P：市场状态（regime）检测 → 三档参数表（牛/中性/熊）----
        regime = "neutral"
        breadth: float | None = None
        try:
            from aiq.signals.regime import detect_regime, regime_params, save_regime
            ib = ctx.view.market_index("000300") if ctx.view is not None else None
            if ctx.snapshot is not None and not ctx.snapshot.empty:
                chg = pd.to_numeric(ctx.snapshot.get("change_pct"), errors="coerce").dropna()
                if len(chg) > 10:
                    breadth = float((chg > 0).mean())
            zt_avg = None
            try:
                zrows = ctx.store.query(
                    "SELECT trade_date, COUNT(*) AS n FROM limit_up_pool "
                    "GROUP BY trade_date ORDER BY trade_date DESC LIMIT 20")
                if len(zrows) >= 10:
                    zt_avg = float(np.mean([r["n"] for r in zrows]))
                else:
                    # P（2026-08-04 审计 E1）：涨停池断供告警——limit_up_pool 自
                    # 08-02 起无新数据（zt 腿静默失效，regime 退化为 2 信号）
                    logger.warning(
                        "limit_up_pool 涨停池数据不足（%d 日 <10），regime 热度腿失效："
                        "请检查 fetch 任务（断供自 %s 起）",
                        len(zrows),
                        zrows[0]["trade_date"] if zrows else "无数据")
            except Exception:  # noqa: BLE001
                pass
            regime = detect_regime(ib, breadth, zt_avg)
            # P（2026-08-04 审计 C10）：regime 写入 ctx——趋势过滤的 bear 分支
            # 依赖 ctx.regime，此前从未赋值（恒 "" → bear 跳过分支是死代码）
            ctx.regime = regime
            save_regime(ctx.store, regime, ctx.now.date().isoformat())
        except Exception as e:  # noqa: BLE001
            logger.warning("regime 检测失败（中性兜底）: %s", e)
        rp = regime_params(ctx.cfg, regime)
        logger.info("[%s] regime=%s breadth=%s position_frac=%.2f max_positions=%d trailing=%.2f",
                    ctx.cycle_id, regime, f"{breadth:.2f}" if breadth is not None else "-",
                    rp["position_frac"], rp["max_positions"], rp["trailing_stop_pct"])
        # P1 动态分位阈值：当日 final_score 高于 p(buy_top_quantile) → 候选买入
        dyn_thr = None
        if sig.get("dynamic_threshold", True):
            scores_list = list(ctx.predictions.values())
            if scores_list:
                q = float(np.quantile(scores_list, rp["buy_top_quantile"]))
                # 用 ML 分位近似最终分分位（聚合前无法精确）；作为弱市兜底候选
                dyn_thr = max(0.5, min(q, 0.9))
        # P（2026-08-08 动量加成）：f_momentum_20_60 与模型分 rank 平均，按 regime 取权重。
        # 两年样本外验证（历史模型 2024-07/2025-07 截止）：牛市 w=0.3 最优（两年
        # 0.0437/0.0482）、熊市 w=0.5 最优（2024 熊市模型 IC 0.0467 vs 动量 0.0051）、
        # 中性 0.4 折中；反转加成（f_ret_20）确认有害（-0.03）不采用。
        _mbw = float(sig.get("momentum_blend_weight", 0.0))
        if regime == "bear":
            _mbw = float(sig.get("bear_momentum_blend_weight", 0.5))
        elif regime == "neutral":
            _mbw = float(sig.get("neutral_momentum_blend_weight", 0.4))
        ml_scores = ctx.predictions
        if _mbw > 0 and ctx.features is not None \
                and "f_momentum_20_60" in ctx.features.columns:
            try:
                _sym = [str(s) for s in ctx.features["symbol"]]
                _sc = np.array([ml_scores.get(s, 0.0) for s in _sym], dtype=float)
                _sr = pd.Series(_sc).rank(pct=True).to_numpy()
                _mr = pd.Series(ctx.features["f_momentum_20_60"].astype(float))
                _mr = _mr.rank(pct=True).to_numpy()
                _adj = (_mbw * _sr + (1.0 - _mbw) * _mr).astype(float)
                ml_scores = dict(zip(_sym, _adj))
                logger.info("[%s] 动量加成 regime=%s w=%.1f", ctx.cycle_id, regime, _mbw)
            except Exception as _me:  # noqa: BLE001
                logger.warning("动量加成失败（用纯模型分）: %s", _me)
        recs = combine(ml_scores, ctx.news_scores, ctx.agent_verdicts,
                       w_ml=w_ml, w_news=w_news, w_agent=w_agent,
                       buy_threshold=buy_thr, sell_threshold=sell_thr,
                       holdings=holdings_set, board_map=board_map,
                       dynamic_buy_threshold=dyn_thr,
                       news_clamp=float(sig.get("news_clamp", 0.3)))
        rl_weights = _rl_advise(ctx.cfg, ctx.store, recs, ctx.snapshot)
        ctx.rl_weights = rl_weights
        for r in recs:
            r["rl_weight"] = rl_weights.get(r["symbol"], 0.0)
        # ---- P：卖出→买入 24h 冷却（同股当天卖出后不立即反手买，防归一化抖动来回打脸）----
        cooldown_h = float(sig.get("sell_buy_cooldown_hours", 24))
        if cooldown_h > 0:
            try:
                _cut = (ctx.now - pd.Timedelta(hours=cooldown_h)).isoformat()
                _sold = {r["symbol"] for r in ctx.store.query(
                    "SELECT symbol FROM recommendation WHERE ts>=? AND action='sell'", (_cut,))}
                for r in recs:
                    if r["action"] == "buy" and r["symbol"] in _sold:
                        r["action"] = "hold"
                        r["reasons"].append("24h 内卖出过，买入冷却")
            except Exception as e:  # noqa: BLE001
                logger.warning("卖出冷却检查失败: %s", e)
        # P（2026-08-08 用户痛点）：弱市极端超跌候选过滤——模型有强超跌偏好
        # （pred vs f_ret_20 横截面 IC=-0.51，实证），牛/震荡市反转有效，但持续
        # 下跌市（宽度<50%）极端超跌（过去20日跌>25%）多为基本面崩坏/接飞刀
        # （超跌组未来5日 -1.73% vs 其余 +0.43%，p=0.059）。仅在弱市对极端
        # 超跌降级，不碰模型超跌偏好本身（中性化实证会降 IC）。
        try:
            _weak = (getattr(ctx, "regime", None) in ("bear", "neutral")
                     and ctx.snapshot is not None and not ctx.snapshot.empty)
            _weak_breadth = None
            if _weak:
                _chg = pd.to_numeric(ctx.snapshot.get("change_pct"), errors="coerce").dropna()
                if len(_chg) > 10:
                    _weak_breadth = float((_chg > 0).mean())
            _extreme_dd = float(sig.get("weak_extreme_drawdown", -0.25))
            if (_weak_breadth is not None and _weak_breadth < 0.50
                    and getattr(ctx, "features", None) is not None
                    and "f_ret_20" in ctx.features.columns):
                _ret20 = dict(zip(ctx.features["symbol"].astype(str),
                                  ctx.features["f_ret_20"]))
                for _r in recs:
                    if _r["action"] != "buy":
                        continue
                    _r20 = _ret20.get(str(_r["symbol"]))
                    if _r20 is not None and _r20 == _r20 and _r20 < _extreme_dd:
                        _r["action"] = "hold"
                        _r["reasons"].append(
                            f"弱市极端超跌过滤：过去20日 {_r20:.0%}（接飞刀风险）")
        except Exception as e:  # noqa: BLE001
            logger.warning("弱市超跌过滤失败（继续）: %s", e)
        # ---- P（2026-08-04 修复）：买入趋势过滤器 regime/通过率自适应 ----
        # 实现见模块级 _adaptive_trend_filter（内联块提取，行为逐行不变）
        if sig.get("trend_filter", True) and ctx.view is not None:
            try:
                _buys = [r for r in recs if r["action"] == "buy"]
                if _buys:
                    _bars = ctx.view.bars_bulk_map(sorted({r["symbol"] for r in _buys}))
                    _adaptive_trend_filter(recs, _bars, getattr(ctx, "regime", None))
            except Exception as e:  # noqa: BLE001
                logger.warning("趋势过滤失败: %s", e)
        # P（2026-08-05 利空硬过滤层）：算法高分 ≠ 可买——当日重大利空的股票即使
        # ML 排名 top-K 也剔除（审计 SignalPipeline 建议：确定性风险过滤，非 LLM
        # 概率裁定）。两条独立证据链：①LLM 情绪分 ≤ 事件止损阈值（-0.4，与持仓
        # 卖出同口径）；②当日新闻标题含硬性利空关键词（立案/退市/造假/违规等——
        # 不依赖 LLM 判读，公告标题本身即确定性信号）。
        try:
            _event_thr = float(ctx.cfg.get("risk_rules", {}).get("event_sell_threshold", -0.4))
            _hard_bad = ("立案调查", "立案侦查", "终止上市", "退市风险", "重大违法",
                         "财务造假", "虚假记载", "违规担保", "资金占用", "被实施退市风险")
            _bad_news: dict[str, str] = {}
            if ctx.news_scores:
                for _s, _n in ctx.news_scores.items():
                    if _n is not None and _n <= _event_thr:
                        _bad_news[_s] = f"新闻情绪 {_n:.2f} 重大利空"
            if _bad_news:
                _nrows = ctx.store.query(
                    "SELECT symbol, title FROM news WHERE publish_time>=? ",
                    (f"{ctx.now.date().isoformat()} 00:00:00",))
                for _nr in _nrows:
                    _sym = str(_nr["symbol"] or "").zfill(6)
                    _t = str(_nr["title"] or "")
                    if any(_k in _t for _k in _hard_bad):
                        _bad_news[_sym] = f"公告标题含硬性利空：{_t[:40]}"
            for _r in recs:
                if _r["action"] == "buy" and _r["symbol"] in _bad_news:
                    _r["action"] = "hold"
                    _r["is_candidate"] = False
                    _r["confidence"] = min(_r.get("confidence", 0.0), 0.3)
                    _r["reasons"].append(f"利空过滤：{_bad_news[_r['symbol']]}")
        except Exception as e:  # noqa: BLE001
            logger.warning("利空硬过滤失败（继续）: %s", e)
        # P（2026-08-05 用户方向修正）：LLM 裁定汇总（与 ML 隔离后）——对 ML
        # top-K 候选：①LLM 高确信 sell（conviction≥0.7）→ 剔除候选（独立信号
        # 否决，覆盖"算法高分但新闻重大利空"场景）；②LLM 高确信 buy
        # （conviction≥0.6）→ 确认标注；③其余 → ML 排名维持。LLM 分不进
        # final_score（防负相关噪声加权——审计 R4），以"确认/否决"形式参与，
        # verdict 落库供 OOS 评估。
        if ctx.agent_verdicts:
            for _r in recs:
                if _r["action"] != "buy":
                    continue
                _v = ctx.agent_verdicts.get(_r["symbol"])
                if not _v:
                    continue
                _a = _v.get("action") or ""
                _c = float(_v.get("conviction") or 0.0)
                if _a == "sell" and _c >= 0.7:
                    _r["action"] = "hold"
                    _r["is_candidate"] = False
                    _r["confidence"] = min(_r.get("confidence", 0.0), 0.3)
                    _r["reasons"].append(f"LLM 高确信卖出({_c:.1f})，剔除候选")
                elif _a == "buy" and _c >= 0.6:
                    _r["reasons"].append(f"LLM 确认买入({_c:.1f})")
        # P（2026-08-04 第一性原理重写）：删除 holding_risk_sell（ML 垫底双条件）——
        # "排名底部"是数学必然，每天必有持仓落入 → 每天必出卖出（08-03 22 卖 /
        # 08-04 11 卖实证）；模型分低≠该卖。卖出仅由 apply_risk_rules 的硬规则
        # （价格止损/时间/事件/移动止盈）触发。
        # P0-4 持仓生命周期规则（时间止损/成本止损/移动止盈/MA/事件）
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
            try:
                ind_map = load_industry_map(ctx.store)
            except Exception:  # noqa: BLE001
                ind_map = None
            recs = enforce_portfolio_caps(recs, meta, ind_map, rules_cfg)
        # P（2026-08-04 第一性原理重写）：删除 RL veto 层——审计 R8：RL 训练在
        # 噪声排名上（策略学会"不动"，rl_weight 均值 0.0001），veto 全史仅触发
        # 6 次（纯仪式），正权重反而把仓位放大到 max_frac（噪声放大）。
        # rl_weight 保留为 signal 表记录字段（诊断），不参与决策。
        # ---- P：科创板候选上限（688 高波动板块弱市拖累；6-7 月板块日均 -0.35% 最弱）----
        max_star = float(sig.get("max_star_frac", 0.3))
        if 0 < max_star < 1:
            star_buys = [r for r in recs if r["action"] == "buy"
                         and str(r["symbol"]).startswith(("688", "689"))]
            n_buys = sum(1 for r in recs if r["action"] == "buy")
            if n_buys > 0 and len(star_buys) / n_buys > max_star:
                keep = max(1, int(np.ceil(n_buys * max_star)))
                star_buys.sort(key=lambda r: r["final_score"], reverse=True)
                for r in star_buys[keep:]:
                    r["action"] = "hold"
                    r["reasons"].append(f"科创板候选超上限 {max_star:.0%}，降级观望")
        ctx.recs = recs
        ctx.prog("聚合", 85, f"信号聚合 + 风险规则 + RL 仓位建议（regime={regime}）")
        # 落库 signal / recommendation（dry_run 诊断路径跳过，见下）
        cycle_id = ctx.cycle_id
        now_iso = ctx.now.isoformat()
        if not ctx.dry_run:
            ctx.store.executemany(
                "INSERT INTO signal(cycle_id, ts, symbol, ml_score, news_score, rl_weight, "
                "final_score, action, confidence, is_candidate, raw_score) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                [(cycle_id, now_iso, r["symbol"], r.get("ml_score"), r.get("news_score"),
                  r.get("rl_weight"), r["final_score"], r["action"], r.get("confidence"),
                  int(bool(r.get("is_candidate"))), r.get("raw_score")) for r in recs])
        active_recs = [r for r in recs if r["action"] in ("buy", "sell")]
        ctx.active_recs = active_recs
        ctx.n_recs = len(active_recs)
        paper_capital = float(ctx.cfg["paper"]["initial_capital"])
        position_frac = rp["position_frac"]
        max_frac = rp["max_frac"]
        # P：熊市宽度缩仓——当日上涨占比 <40% 时基础仓位再减半（6-7 月市场特征）
        if (sig.get("bear_width_halving", True) and regime == "bear"
                and breadth is not None and breadth < 0.40):
            position_frac *= 0.5
        snap = ctx.snapshot
        for r in active_recs:
            price = None
            if snap is not None:
                m = snap["symbol"] == r["symbol"]
                if m.any():
                    price = float(snap.loc[m, "price"].iloc[0])
            tq = None
            if r["action"] == "buy" and price:
                # P（2026-08-04 重写）：RL veto 已删——rl_weight 仅作诊断记录，
                # 不再放大仓位（审计 R8：训练在噪声排名上，正权重=噪声放大）
                frac = min(max(position_frac, 0.01), max_frac)
                tq = round_buy_qty(r["symbol"], paper_capital * frac / price)
            elif r["action"] == "sell":
                tq = 0
            # P（2026-08-04 三路审计 H2）：tq 写回内存 rec——原来只插库不回传，
            # 执行器 rec.get("target_qty") 恒 None → 回退 5% 默认预算 → RL 增持/减仓
            # （rl_weight 加成的 frac）从未生效，推荐表数字与实盘成交脱节。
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
                channel = WeixinChannel()
                result = channel.push(title, "\n".join(lines[:8]))
                ctx.store.insert_push_log(ctx.now.isoformat(), "weixin", title,
                                          str(abs(hash("\n".join(lines))))[:16],
                                          "ok" if result.ok else "failed")
                logger.info("持仓异动告警推送: %s", "、".join(lines[:8]))
        except Exception as e:  # noqa: BLE001
            logger.warning("盘中告警失败: %s", e)


# ---------------------------------------------------------------------------
# 11. 推送（新信号）
# ---------------------------------------------------------------------------
class PushStage(Stage):
    name = "推送"

    def run(self, ctx: CycleContext) -> None:
        if ctx.dry_run:
            return
        ctx.prog("推送", 95, "微信推送检查")
        # cycle 模块反向依赖本模块（run_stages），_maybe_push 保留局部导入防循环
        from aiq.pipeline.cycle import _maybe_push
        _maybe_push(ctx.store, ctx.cfg, ctx.cycle_id, ctx.now, ctx.active_recs)


# 阶段注册表（顺序敏感）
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
            logger.warning("[%s] 阶段 %s 降级继续: %s", ctx.cycle_id, st.name, e)
            ctx.error = str(e)
