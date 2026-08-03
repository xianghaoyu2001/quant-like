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

from aiq.common import calendar as _calendar
from aiq.common.net import run_with_deadline
from aiq.common.timezone import now as now_cn
from aiq.config import load_config
from aiq.data.point_in_time import PointInTimeView
from aiq.data.provider import DataProvider
from aiq.data.sqlite_store import SqliteStore
from aiq.data.universe import build_universe
from aiq.features.pipeline import _load_sentiment_by_date, compute_features
from aiq.llm.agents_bridge import AnalysisContext, get_agent_port
from aiq.llm.deepseek_client import DeepSeekClient
from aiq.llm.sentiment import aggregate_symbol_score, score_news_sentiment
from aiq.ml import registry
from aiq.paper.account import PaperAccount
from aiq.paper.live import execute_recommendations
from aiq.signals.aggregator import combine, rank_normalize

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
        from aiq.pipeline.auto import is_paused, resolve_intraday_times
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
        view = PointInTimeView(ctx.store, ctx.now, registry.current_data_version(),
                               intraday_snapshot=ctx.snapshot)
        ctx.view = view
        feature_version = registry.gen_feature_version()
        sentiment = _load_sentiment_by_date(ctx.store)
        from aiq.data.industry import load_industry_map
        features = compute_features(ctx.now, view, ctx.universe, feature_version,
                                    sentiment_by_date=sentiment,
                                    industry_map=load_industry_map(ctx.store))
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
        from aiq.ml.lgb_model import predict as lgb_predict
        latest = ctx.store.latest_model("lgb")
        model_path = None
        if latest:
            model_path = registry.resolve_model_path(latest["path"],
                                                     ctx.cfg["paths"]["data_dir"])
            ctx.model_version = latest["model_version"]
        if model_path and ctx.features is not None and not ctx.features.empty:
            scores = lgb_predict(model_path, ctx.features)
            ctx.predictions = dict(zip(ctx.features["symbol"], scores))
            ctx.prog("ML 推理", 25, f"LightGBM 预测完成（{len(ctx.predictions)} 只）")
            # 预测落库（记录真实模型版本，可追溯）
            ctx.store.save_prediction(
                [{"symbol": s, "date": d, "prob_buy": None,
                  "score": float(sc), "rank": 0}
                 for s, d, sc in zip(ctx.features["symbol"],
                                     ctx.features["date"], scores)],
                model_version=ctx.model_version, ts=ctx.now.isoformat())


# ---------------------------------------------------------------------------
# 6. LLM 候选池 + 新闻情绪（预算熔断 + 缓存复用）
# ---------------------------------------------------------------------------
_SHALLOW_SYSTEM = ("你是A股组合经理。基于 ML 评分与新闻情绪快速裁定："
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
        w_ml = float(sig.get("w_ml", 0.45))
        w_news = float(sig.get("w_news", 0.30))
        w_agent = float(sig.get("w_agent", 0.25))
        buy_thr = float(sig.get("buy_threshold", 0.65))
        board_map = {s: _board(s) for s in ctx.predictions}
        # 预聚合（无 LLM 信息）拿最终分排名：确保"最终分前 N 名"一定进 LLM 池
        recs_proto = combine(ctx.predictions, {}, {}, w_ml=w_ml, w_news=w_news,
                             w_agent=w_agent, buy_threshold=buy_thr,
                             board_map=board_map)
        # ensure 池 ≥ 候选名额+缓冲（默认 8）：LLM 池按无 LLM 排序构建，
        # 而最终候选位会因 news/agent 加分漂移——扩大 ensure 吸收错位
        ensure_k = int(ctx.cfg["llm"].get("ensure_top_k", 8))
        top_ensured = [r["symbol"] for r in recs_proto[:ensure_k]]
        top_n = int(ctx.cfg["llm"]["analysis_top_n"])
        pool = [s for s, _ in sorted(ctx.predictions.items(),
                                     key=lambda kv: (kv[1], kv[0]), reverse=True)][:top_n]
        holdings = {p["symbol"] for p in ctx.store.query("SELECT symbol FROM paper_position")}
        ctx.holdings = holdings
        pool = list(dict.fromkeys(top_ensured + pool + sorted(holdings)))
        cap = ctx.cfg["universe"]["top_n_candidates"] + len(holdings)
        if len(pool) > cap:
            keep = list(dict.fromkeys(top_ensured + sorted(holdings)))
            cut = [s for s in pool if s not in keep]
            pool = keep + cut[:max(0, cap - len(keep))]
        ctx.llm_pool = pool  # type: ignore[attr-defined]
        ctx.top_ensured = top_ensured  # type: ignore[attr-defined]

        if not ctx.cfg["llm"].get("enabled", True):
            ctx.llm_available = False
            ctx.llm_degraded_reason = "llm.enabled=false"
            return
        # P1 预算熔断：当日 LLM 花费超预算 → 跳过新闻与智能体（降级纯 ML）
        from aiq.llm.cost import make_tracker, over_budget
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
        pool = getattr(ctx, "llm_pool", []) or []
        if not pool:
            return
        concurrency = int(ctx.cfg["llm"].get("agent_concurrency", 3))
        # 多智能体分析（传给智能体的 ML 分用百分位归一化 0-1）
        pred_rank = rank_normalize(ctx.predictions)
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
        by_symbol: dict[str, dict] = {}
        fresh_pool = [sym for sym in pool if sym not in reused]
        # 成本分级：深度池（最终分前 deep_dive_top_n + 持仓）走完整 5 角色链，
        # 浅层池只做单次组合经理裁定（输出同构，聚合层无感）
        deep_n = int(ctx.cfg["llm"].get("deep_dive_top_n", 5))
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
                    from aiq.data.events import load_events_asof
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
                                            ml_score=None,  # LLM 与 ML 分隔离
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
                from aiq.llm.agents_local import _fmt_ctx as _fmt
                _a = AnalysisContext(symbol=sym,
                                     bars=ctx.view.bars(sym) if ctx.view else None,
                                     news=ctx.view.news([sym]) if ctx.view else None,
                                     fundamentals=(ctx.view.fundamentals(sym)
                                                   if ctx.view else None),
                                     news_score=ctx.news_scores.get(sym),
                                     extra={"_up_to": ctx.now.isoformat()})
                ctx_snap = _fmt({"symbol": sym, "bars": _a.bars, "news": _a.news,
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
    """RL 仓位建议：用 PPO 模型预测目标权重（与 PortfolioEnv obs/动作协议一致）。"""
    model_dir = __import__("pathlib").Path(cfg["paths"]["data_dir"]) / "models"
    if not cfg["rl"].get("enabled", True):
        return {}
    zips = sorted(model_dir.glob("ppo_*.zip")) if model_dir.exists() else []
    if not zips:
        return {}
    try:
        import numpy as np
        from stable_baselines3 import PPO
        model = PPO.load(str(zips[-1]))
    except Exception as e:  # noqa: BLE001
        logger.warning("RL 模型加载失败，跳过仓位建议: %s", e)
        return {}
    try:
        prices = {str(r["symbol"]).zfill(6): float(r["price"]) for _, r in snapshot.iterrows()
                  if pd.notna(r.get("price"))}
        total = float(cfg["paper"]["initial_capital"])
        n = int(model.observation_space.shape[0]) // 2 - 1
        top = [r for r in sorted(recs, key=lambda x: x["final_score"], reverse=True)][:n]
        if len(top) < 2:
            return {}
        syms = [r["symbol"] for r in top]
        paper_rows = store.query("SELECT symbol, qty, avg_cost FROM paper_position")
        hold_val = {p["symbol"]: int(p["qty"]) * prices.get(p["symbol"], float(p["avg_cost"]))
                    for p in paper_rows}
        cash = max(0.0, total - sum(hold_val.values()))
        w_cur = np.zeros(n + 1, dtype=np.float32)
        w_cur[0] = cash / total
        for i, s in enumerate(syms):
            w_cur[i + 1] = hold_val.get(s, 0.0) / total
        sc = np.array([max(0.0, min(1.0, r.get("ml_score") or 0.0)) for r in top],
                      dtype=np.float32)
        chg = [float(r.get("change_pct") or 0.0) for _, r in snapshot.iterrows()
               if pd.notna(r.get("change_pct"))]
        mkt = np.array([(np.mean(chg) if chg else 0.0) / 100.0], dtype=np.float32)
        obs_parts: list = [w_cur, sc, mkt]
        # P1-2.8 新 obs 协议（奇数维度 2n+3）含横截面离散度；旧模型（偶数维度）兼容
        if int(model.observation_space.shape[0]) % 2 == 1:
            cs = float(np.std(chg)) / 100.0 if len(chg) > 1 else 0.0
            obs_parts.append(np.array([cs], dtype=np.float32))
        obs = np.concatenate(obs_parts).astype(np.float32)
        action, _ = model.predict(obs, deterministic=True)
        max_w = float(cfg["rl"]["max_weight"])
        from aiq.rl.position_adjust import decode_target_weights
        w_new = decode_target_weights(action, len(syms), max_w)
        target_w = {s: float(w_new[i + 1]) for i, s in enumerate(syms)}
        cur_w = {s: float(w_cur[i + 1]) for i, s in enumerate(syms)}
        from aiq.rl.position_adjust import advise
        adjusts = advise(target_w, cur_w, prices, total,
                         adjust_threshold=cfg["rl"]["adjust_threshold"])
        return {a["symbol"]: a["delta_weight"] for a in adjusts}
    except Exception as e:  # noqa: BLE001
        logger.warning("RL 仓位建议失败: %s", e)
        return {}


def _holding_risk_sell(recs: list[dict], holdings: set[str],
                       threshold: float = 0.25,
                       raw_threshold: float = 0.15) -> list[dict]:
    """持仓风控：ML 相对分垫底的持仓股强制给卖出建议（不依赖 LLM 裁定）。

    双条件（防归一化漂移误杀，8-3 事故修复）：归一化分垫底 AND 原始分绝对低——
    归一化分位随全市场分布漂移（早盘/午盘整体分变化导致 0.998→0.006 假信号），
    原始分稳定（实测 605566 两时点原始分完全一致 0.2529）。
    """
    out = list(recs)
    for r in out:
        if r["symbol"] in holdings and r["action"] != "sell":
            ml = r.get("ml_score")
            raw = r.get("raw_score")
            if ml is not None and ml < threshold and (raw is None or raw < raw_threshold):
                r["action"] = "sell"
                r["confidence"] = min(r.get("confidence", 0.0), 0.3)
                r["reasons"].append(
                    f"持仓风控：ML 分 {ml:.2f} 垫底且原始分 "
                    + (f"{raw:.3f} 低于 {raw_threshold}" if raw is not None
                       else "低于绝对门槛"))
    return out


# ---------------------------------------------------------------------------
# 8. 聚合 → 推荐
# ---------------------------------------------------------------------------
class AggregateStage(Stage):
    name = "聚合"
    fatal = True

    def run(self, ctx: CycleContext) -> None:
        from aiq.backtest.broker import round_buy_qty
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
        # P1 动态分位阈值：当日 final_score 高于 p(buy_top_quantile) → 候选买入
        dyn_thr = None
        if sig.get("dynamic_threshold", True):
            scores_list = list(ctx.predictions.values())
            if scores_list:
                q = float(np.quantile(scores_list, float(sig.get("buy_top_quantile", 0.95))))
                # 用 ML 分位近似最终分分位（聚合前无法精确）；作为弱市兜底候选
                dyn_thr = max(0.5, min(q, 0.9))
        holdings_set = {p["symbol"] for p in ctx.store.query("SELECT symbol FROM paper_position")}
        ctx.holdings = holdings_set
        recs = combine(ctx.predictions, ctx.news_scores, ctx.agent_verdicts,
                       w_ml=w_ml, w_news=w_news, w_agent=w_agent,
                       buy_threshold=buy_thr, sell_threshold=sell_thr,
                       holdings=holdings_set, board_map=board_map,
                       dynamic_buy_threshold=dyn_thr)
        rl_weights = _rl_advise(ctx.cfg, ctx.store, recs, ctx.snapshot)
        ctx.rl_weights = rl_weights
        for r in recs:
            r["rl_weight"] = rl_weights.get(r["symbol"], 0.0)
        # 持仓风控：ML 相对分垫底的持仓股强制卖出建议
        recs = _holding_risk_sell(
            recs, holdings_set, float(sig.get("sell_ml_threshold", 0.25)),
            raw_threshold=float(sig.get("sell_ml_raw_threshold", 0.15)))
        # P0-4 持仓生命周期规则（时间止损/成本止损/移动止盈/MA/事件）
        from aiq.signals.risk_rules import (apply_risk_rules,
                                            enforce_portfolio_caps)
        rules_cfg = ctx.cfg.get("risk_rules", {})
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
            from aiq.data.industry import load_industry_map
            try:
                ind_map = load_industry_map(ctx.store)
            except Exception:  # noqa: BLE001
                ind_map = None
            recs = enforce_portfolio_caps(recs, meta, ind_map, rules_cfg)
        # RL 与信号融合（rl_mode 可配：veto 否决 / blend 只放大 / ignore 忽略）
        rl_mode = str(sig.get("rl_mode", "veto"))
        for r in recs:
            if r["action"] == "buy" and rl_mode == "veto" and r.get("rl_weight", 0.0) <= -0.05:
                r["action"] = "hold"
                r["confidence"] = min(r["confidence"], 0.2)
                r["reasons"].append("RL 建议减持，否决买入")
        ctx.recs = recs
        ctx.prog("聚合", 85, "信号聚合 + 风险规则 + RL 仓位建议")
        # 落库 signal / recommendation
        cycle_id = ctx.cycle_id
        now_iso = ctx.now.isoformat()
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
        position_frac = float(sig.get("position_frac", 0.05))
        max_frac = float(sig.get("max_frac", 0.15))
        snap = ctx.snapshot
        for r in active_recs:
            price = None
            if snap is not None:
                m = snap["symbol"] == r["symbol"]
                if m.any():
                    price = float(snap.loc[m, "price"].iloc[0])
            tq = None
            if r["action"] == "buy" and price:
                if rl_mode == "ignore":
                    frac = position_frac
                else:
                    frac = min(max(position_frac + max(r.get("rl_weight", 0.0), 0.0), 0.01),
                               max_frac)
                tq = round_buy_qty(r["symbol"], paper_capital * frac / price)
            elif r["action"] == "sell":
                tq = 0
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
                     "last_price": last, "peak_price": p.get("peak_price") or last}
    return meta


# ---------------------------------------------------------------------------
# 9. 模拟盘
# ---------------------------------------------------------------------------
class PaperStage(Stage):
    name = "模拟盘"

    def run(self, ctx: CycleContext) -> None:
        if ctx.dry_run:
            return
        ctx.prog("模拟盘", 92, "模拟盘结算与成交")
        try:
            paper = PaperAccount(ctx.store, ctx.cfg)
            paper.settle(ctx.now.date().isoformat())
            for r in ctx.active_recs:
                r["ts"] = ctx.now.isoformat()
            # 实时撮合约束：由快照推导今日涨跌停价（昨收×(1±幅度)）
            from aiq.backtest.broker import BarInfo as _BarInfo
            from aiq.common.constants import price_limit_ratio as _plr
            st_syms = {r["symbol"] for r in ctx.store.query(
                "SELECT symbol FROM instrument WHERE name LIKE '%ST%'")}
            bar_info: dict[str, _BarInfo] = {}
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
                    ratio = 0.05 if sym in st_syms else _plr(sym)
                    prev = price / (1 + chg / 100.0) if chg is not None and chg > -100 else None
                    bar_info[sym] = _BarInfo(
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
