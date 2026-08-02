"""全链路回放回测（P0-2）——回测决策路径与实盘一致。

问题：run_offline_backtest 只用 ML 分数等权 top-k，而实盘是
ML×新闻情绪×智能体裁定×RL×风险规则的加权组合——回测的策略不是实盘策略。

本模块：对窗口内每个决策日 T，用与实盘完全相同的路径重建信号：
  - ML 分：walk-forward 模型回放（P0-1）
  - 新闻情绪：读 news_sentiment 缓存（as-of：publish_time <= T 的新闻，
    聚合规则与实盘 aggregate_symbol_score 一致：均值×1.2）
  - 智能体裁定：读 agent_verdict 缓存（决策日 = T 的裁定）
  - 聚合：combine（同权重/阈值/动态分位）+ 持仓风控 + 风险规则（持仓来自
    上一遍回测演进结果，两遍迭代收敛）
  - 撮合：复用 backtest.engine（T+1 开盘、涨跌停、费用）

LLM 缓存未命中时降级（该日该分量缺失），不回放调用 LLM（省钱）。
RL 仓位建议在批量回放中不注入（其效果由 scripts/eval_rl_oos.py 单独评估）。

结果落库 replay_run / replay_trade（独立表，不污染 signal/推荐/模拟盘）。
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from aiq.common.timezone import now as tz_now
from aiq.common.task_lock import exclusive
from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore
from aiq.ml import registry
from aiq.ml.walk_forward import predict_walk_forward
from aiq.signals.aggregator import ACTION_SCORE, combine, rank_normalize

logger = logging.getLogger(__name__)

_REPLAY_SIGNAL_WEIGHTS = {"ml": 0.45, "news": 0.30, "agent": 0.25}


def load_llm_cache(store: SqliteStore, start: str, end: str,
                   symbols: list[str] | None = None) -> tuple[dict, dict]:
    """加载 LLM 缓存：返回 (news_scores_by_date, agent_by_date)。

    news_scores_by_date: {date: {symbol: score}}——按新闻发布时间 as-of 聚合
    （publish_time <= date），聚合 = mean×1.2（与实盘 aggregate_symbol_score 一致）。
    agent_by_date: {date: {symbol: {action, conviction, reasoning}}}——
    决策日（ts 前 10 位）匹配。
    """
    news_rows = store.query(
        "SELECT n.symbol, substr(n.publish_time,1,10) AS d, s.score "
        "FROM news n JOIN news_sentiment s ON n.news_id=s.news_id "
        "WHERE n.publish_time>=? AND n.publish_time<=?",
        (start, end))
    news_by_date: dict[str, dict[str, list[float]]] = {}
    for r in news_rows:
        d = str(r["d"] or "")[:10]
        if not d or d < start or d > end:
            continue
        if symbols is not None and r["symbol"] not in symbols:
            continue
        try:
            sc = float(r["score"])
        except (TypeError, ValueError):
            continue
        news_by_date.setdefault(d, {}).setdefault(r["symbol"], []).append(sc)
    news_scores = {d: {s: float(np.clip(np.mean(v) * 1.2, -1, 1))
                       for s, v in syms.items()}
                   for d, syms in news_by_date.items()}

    agent_rows = store.query(
        "SELECT substr(ts,1,10) AS d, symbol, action, conviction, reasoning "
        "FROM agent_verdict WHERE ts>=? AND ts<=?",
        (start, end))
    agent_by_date: dict[str, dict[str, dict]] = {}
    for r in agent_rows:
        d = str(r["d"] or "")[:10]
        if not d:
            continue
        agent_by_date.setdefault(d, {})[r["symbol"]] = {
            "action": r["action"], "conviction": float(r["conviction"] or 0.0),
            "reasoning": r.get("reasoning") or ""}
    return news_scores, agent_by_date


def build_replay_signals(cfg: dict, store: SqliteStore, features: pd.DataFrame,
                         news_scores_by_date: dict, agent_by_date: dict,
                         holdings_by_date: dict[str, set[str]] | None = None,
                         board_map: dict[str, str] | None = None) -> dict:
    """按日重建实盘路径信号（combine + 持仓风控），返回 {date: [(symbol, score)]}。

    holdings_by_date: {date: set(symbol)} 持仓（上一遍回测演进）；None 时按
    agent/新闻利空出卖出信号但无持仓兜底。
    """
    sig = cfg.get("signals", {})
    w_ml = float(sig.get("w_ml", 0.45))
    w_news = float(sig.get("w_news", 0.30))
    w_agent = float(sig.get("w_agent", 0.25))
    buy_thr = float(sig.get("buy_threshold", 0.65))
    sell_thr = float(sig.get("sell_threshold", 0.35))
    dyn_on = bool(sig.get("dynamic_threshold", True))
    dyn_q = float(sig.get("buy_top_quantile", 0.95))
    sell_ml_thr = float(sig.get("sell_ml_threshold", 0.25))
    out: dict[str, list[tuple[str, float]]] = {}
    for d, g in features.groupby("date", sort=True):
        dstr = str(d)[:10]
        ml = dict(zip(g["symbol"], g["score"].astype(float)))
        news = news_scores_by_date.get(dstr, {})
        agents = agent_by_date.get(dstr, {})
        holdings = (holdings_by_date or {}).get(dstr, set())
        # 动态分位阈值（用当日 ML 分近似，弱市兜底候选）
        dyn_thr = None
        if dyn_on and len(ml) >= 10:
            q = float(np.quantile(list(ml.values()), dyn_q))
            dyn_thr = max(0.5, min(q, 0.9))
        recs = combine(ml, news, agents, w_ml=w_ml, w_news=w_news, w_agent=w_agent,
                       buy_threshold=buy_thr, sell_threshold=sell_thr,
                       holdings=holdings, board_map=board_map,
                       dynamic_buy_threshold=dyn_thr)
        # 持仓风控（与实盘 _holding_risk_sell 一致）
        for r in recs:
            if r["symbol"] in holdings and r["action"] != "sell" and r.get("ml_score") is not None:
                if r["ml_score"] < sell_ml_thr:
                    r["action"] = "sell"
        active = [r for r in recs if r["action"] in ("buy", "sell")]
        if active:
            out[dstr] = [(r["symbol"], r["final_score"]) for r in active]
    return out


def _holdings_evolve(bt_result, dates: list[str]) -> dict[str, set[str]]:
    """从回测持仓快照推演每日持仓集（pos_snapshots 与 dates 对齐）。"""
    holdings_by_date: dict[str, set[str]] = {}
    snaps = bt_result.positions_by_date
    for d, snap in zip(dates, snaps):
        holdings_by_date[str(d)] = {s for s, q in snap.items() if q > 0}
    return holdings_by_date


@exclusive("backtest")
def run_replay_backtest(cfg: dict | None = None, start: str | None = None,
                        end: str | None = None, top_k: int = 5,
                        passes: int = 2, store=None):
    """全链路回放回测（决策路径 = 实盘）。返回 BacktestResult。"""
    from aiq.backtest.engine import run_backtest as bt_engine
    from aiq.data.industry import load_industry_map
    from aiq.features.pipeline import _load_sentiment_by_date, compute_features_bulk
    from aiq.ml.labels import make_labels
    from aiq.pipeline.backtest import _load_bars
    from aiq.pipeline.progress import write_progress as _wp

    cfg = cfg or load_config()
    store = store or SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = registry.current_data_version()
    end = end or tz_now().strftime("%Y-%m-%d")
    start = start or (pd.Timestamp(end) - pd.Timedelta(days=365 * 2 + 30)).strftime("%Y-%m-%d")

    def prog(phase: str, pct: int, msg: str, status: str = "running",
             error: str | None = None):
        _wp(cfg, "replay", phase, pct, msg, status=status, error=error)

    prog("准备", 5, f"回放窗口 {start} ~ {end}")
    # 预热窗口：特征需 65 根 bar 预热（technical.MIN_BARS），往前多拉 200 天
    warmup_start = (pd.Timestamp(start) - pd.Timedelta(days=200)).strftime("%Y-%m-%d")
    symbols = [r["symbol"] for r in store.query("SELECT symbol FROM instrument WHERE status='active'")]
    bars_by_symbol = _load_bars(store, symbols, dv, warmup_start, end, min_bars=65)
    prog("数据", 10, f"行情加载完成（{len(bars_by_symbol)} 只，含预热）")
    fund_by_symbol = {}
    for sym in bars_by_symbol:
        f = pd.DataFrame(store.query(
            "SELECT * FROM fundamental WHERE symbol=? AND data_version=?", (sym, dv)))
        if not f.empty:
            fund_by_symbol[sym] = f
    idx_rows = store.load_bars("000300", dv, start=warmup_start, end=end)
    index_bars = None
    if len(idx_rows) >= 100:
        index_bars = pd.DataFrame(idx_rows)
        index_bars["trade_date"] = pd.to_datetime(index_bars["trade_date"])
    features = compute_features_bulk(bars_by_symbol, fund_by_symbol, "replay",
                                     index_bars=index_bars,
                                     industry_map=load_industry_map(store),
                                     sentiment_by_date=_load_sentiment_by_date(store))
    if features.empty:
        raise RuntimeError("特征表为空，无法回放")
    features = features[features["date"].astype(str) >= start]
    prog("特征", 30, f"特征表 {len(features)} 行（预热段已剔除）")

    # P0-1 walk-forward 模型回放
    models = store.models_timeline("lgb")
    if not models:
        raise RuntimeError("无可用模型，请先训练")
    features, timeline = predict_walk_forward(
        models, store, features, int(cfg["ml"]["label_h"]), cfg["paths"]["data_dir"])
    prog("预测", 45, f"Walk-forward 预测完成（{len(timeline)} 段）")

    # LLM 缓存注入（as-of 新闻情绪 + 决策日裁定）
    news_scores, agent_by_date = load_llm_cache(store, start, end)
    n_news_days = len(news_scores)
    n_agent_days = len(agent_by_date)
    logger.info("LLM 缓存：新闻情绪 %d 天 / 智能体裁定 %d 天", n_news_days, n_agent_days)
    prog("LLM", 55, f"LLM 缓存注入（新闻 {n_news_days} 天 / 裁定 {n_agent_days} 天）")

    board_map = {s: ("688" if s.startswith(("688", "689"))
                     else "300" if s.startswith(("300", "301", "302")) else "main")
                 for s in features["symbol"]}
    bt_cfg = cfg["backtest"]
    holdings_by_date: dict[str, set[str]] | None = None
    result = None
    for i in range(max(1, passes)):
        prog("信号", 60 + 10 * i, f"重建实盘信号（第 {i + 1} 遍）")
        signals = build_replay_signals(cfg, store, features, news_scores,
                                       agent_by_date, holdings_by_date, board_map)
        n_sig_days = len(signals)
        result = bt_engine(cfg=bt_cfg, signals=signals, bars_lookup=bars_by_symbol,
                           benchmark=bars_by_symbol.get(cfg["backtest"]["benchmark"]),
                           top_k=top_k, run_id=registry.gen_run_id())
        holdings_by_date = _holdings_evolve(result, result.dates)
        logger.info("回放第 %d 遍：%d 个决策日有信号，成交 %d 笔",
                    i + 1, n_sig_days, len(result.trades))
    prog("落库", 90, "回放结果落库")

    run_id = result.run_id
    curve = {"dates": [str(d) for d in result.dates],
             "equity": [float(v) for v in result.equity_curve],
             "bench": [float(v) for v in (result.benchmark_curve or [])]}
    meta = {"mode": "full_replay", "timeline": timeline,
            "news_days": n_news_days, "agent_days": n_agent_days,
            "passes": passes, "top_k": top_k}
    store.insert_backtest_run({
        "run_id": run_id, "config_json": json.dumps(cfg, ensure_ascii=False),
        "data_version": dv, "feature_version": "replay",
        "model_version": json.dumps(meta, ensure_ascii=False),
        "start": start, "end": end, "metrics_json": json.dumps(result.metrics, ensure_ascii=False),
        "curve_json": json.dumps(curve, ensure_ascii=False),
        "status": "done"})
    store.insert_backtest_trades(run_id, result.trades)
    prog("完成", 100, f"回放完成：{len(result.trades)} 笔成交", status="done")
    return result


def replay_today_decision(cfg: dict | None = None, date: str | None = None,
                          dry_run: bool = True) -> dict:
    """单日实盘路径复现（诊断用）：对 date（默认今天）重建完整决策链。

    不写 signal/recommendation/paper（只读缓存与持仓），输出 recs 摘要。
    """
    from aiq.pipeline.stages import (AgentStage, AggregateStage, CycleContext,
                                     FeatureStage, MlStage, NewsStage,
                                     UniverseStage, run_stages)
    from aiq.common.timezone import now as tz_now

    cfg = cfg or load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    d = date or tz_now().strftime("%Y-%m-%d")
    decision_at = datetime.strptime(d + " 15:05", "%Y-%m-%d %H:%M")

    # 用当日日线伪造快照（收盘后视角）
    rows = store.query(
        "SELECT symbol, close, volume FROM daily_bar WHERE trade_date=? "
        "AND data_version=?", (d, registry.current_data_version()))
    import pandas as pd
    snap = pd.DataFrame([{"symbol": r["symbol"], "price": r["close"],
                          "change_pct": 0.0, "volume": r["volume"]} for r in rows])

    def prog(*_a, **_k):
        pass

    from aiq.data.provider import DataProvider
    from aiq.pipeline.cycle import _store
    ctx = CycleContext(cfg=cfg, store=store, provider=DataProvider(),
                       now=decision_at, cycle_id=f"replay_{d}", dry_run=dry_run,
                       force=True, prog=prog)
    # 只跑决策链（跳过校验/快照/模拟盘/推送/告警）
    run_stages(ctx, [UniverseStage(), FeatureStage(), MlStage(),
                     NewsStage(), AgentStage(), AggregateStage()])
    if ctx.status == "error":
        return {"date": d, "status": "error", "error": ctx.error}
    return {"date": d, "status": "ok", "n_universe": ctx.n_universe,
            "n_recs": ctx.n_recs,
            "signals": [{k: r.get(k) for k in ("symbol", "action", "final_score",
                                               "confidence", "reasons")}
                        for r in ctx.active_recs],
            "llm_degraded": ctx.llm_degraded_reason}
