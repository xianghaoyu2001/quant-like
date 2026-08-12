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

from aiq.signals.risk_rules import holding_risk_sell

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
        "SELECT n.symbol, n.publish_time, s.score "
        "FROM news n JOIN news_sentiment s ON n.news_id=s.news_id "
        "WHERE n.publish_time>=? AND n.publish_time<=?",
        (start, end))
    news_by_date: dict[str, dict[str, list[float]]] = {}
    for r in news_rows:
        pt = str(r.get("publish_time") or "")
        d = pt[:10]
        if not d or d < start or d > end:
            continue
        # P：同日微泄漏修复——决策日 15:05 后发布的新闻不得计入当日决策
        # （实盘 15:00 收盘，周期/总结在 15:05 前）；盘后新闻归入下一交易日，
        # 周末边界用交易日历（失败时保守丢弃该条，宁缺毋滥）
        if len(pt) >= 16 and pt[11:16] > "15:05":
            try:
                from aiq.common.calendar import next_trade_date
                nd = next_trade_date(d)
                d = nd.isoformat()
            except Exception:  # noqa: BLE001
                continue
            if d < start or d > end:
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


def _breadth_by_date(bars_lookup: dict[str, pd.DataFrame | None]) -> dict[str, float]:
    """预聚合：每日全市场上涨占比（breadth，回测侧无实时快照）。

    一次性遍历全部 bars，返回 {date: 上涨占比}（当日样本 <10 只的日期跳过）。
    """
    ups: dict[str, int] = {}
    tot: dict[str, int] = {}
    for _s, b in bars_lookup.items():
        if b is None or b.empty or len(b) < 2:
            continue
        b = b.sort_values("trade_date")
        c = b["close"].astype(float)
        chg = (c / c.shift(1) - 1.0).dropna()
        for _d, _v in zip(b["trade_date"].astype(str).iloc[1:], chg):
            _d = _d[:10]
            tot[_d] = tot.get(_d, 0) + 1
            if _v > 0:
                ups[_d] = ups.get(_d, 0) + 1
    return {d: ups.get(d, 0) / n for d, n in tot.items() if n >= 10}


def build_replay_signals(cfg: dict, store: SqliteStore, features: pd.DataFrame,
                         news_scores_by_date: dict, agent_by_date: dict,
                         holdings_by_date: dict[str, set[str]] | None = None,
                         board_map: dict[str, str] | None = None,
                         index_bars: pd.DataFrame | None = None,
                         bars_lookup: dict[str, pd.DataFrame | None] | None = None,
                         rl_advise=None) -> dict:
    """按日重建实盘路径信号（共享决策链 = 实盘 AggregateStage），返回 {date: [(symbol, score)]}。

    P（2026-08-09 同构重构）：此前直接 combine(g["score"])——无动量加成/超跌
    过滤/趋势过滤，回测与实盘决策链分叉（整年回测测的不是部署的算法）。
    现改为 build_decision_chain（aiq.signals.decision），与实盘共享单一来源；
    回测侧 breadth 从 bars_lookup 预聚合；风控卖出由引擎钩子替代
    （apply_risk_rules 需要持仓元信息，回放侧无该管道——引擎层实现）。
    """
    from aiq.signals.decision import build_decision_chain
    out: dict[str, list[tuple[str, float]]] = {}
    breadth_by_date = _breadth_by_date(bars_lookup or {}) if bars_lookup else {}
    if index_bars is not None and not index_bars.empty:
        index_bars = index_bars.sort_values("trade_date")
    for d, g in features.groupby("date", sort=True):
        dstr = str(d)[:10]
        ml = dict(zip(g["symbol"], g["score"].astype(float)))
        news = news_scores_by_date.get(dstr, {})
        agents = agent_by_date.get(dstr, {})
        holdings = (holdings_by_date or {}).get(dstr, set())
        # as-of 指数切片（regime 判据需当日之前 >=70 根）
        ib = None
        if index_bars is not None and not index_bars.empty:
            ib = index_bars[index_bars["trade_date"].astype(str) <= dstr]
        # P（审查 P0 修复）：bars_provider 必须按决策日 as-of 切片——整窗帧含
        # 未来 bar，趋势过滤用窗末收盘/MA 决策 = look-ahead（系统性高估回测）
        def _asof_bars(syms, _d=dstr):
            out = {}
            for s in syms:
                b = (bars_lookup or {}).get(s)
                if b is not None and not b.empty:
                    out[s] = b[b["trade_date"].astype(str) <= _d]
            return out

        # P（2026-08-12 RL A/B）：回放可选接入 rl_advise（rl_weight 落 recs——
        # A/B 验证 RL 权重是否有决策价值；None=不计算）
        _rl = None
        if rl_advise is not None:
            try:
                _rl = lambda recs, _d=dstr: rl_advise(recs, _d)
            except Exception:  # noqa: BLE001
                _rl = None
        recs, _regime = build_decision_chain(
            cfg, ml, g, news, agents, holdings, board_map, ib,
            snapshot=None, store=store, now=dstr, cycle_id=dstr,
            breadth_override=breadth_by_date.get(dstr),
            bars_provider=_asof_bars if bars_lookup else None,
            rl_advise=_rl)
        active = [r for r in recs if r["action"] in ("buy", "sell")]
        if active:
            # P（2026-08-10 动态仓位）：regime 仓位系数随信号输出（与实盘
            # PaperStage 的 position_frac 一致——回测-实盘同构；engine 按
            # position_frac/基础仓位缩放 target 权重，现金保留）
            from aiq.signals.regime import regime_params as _rp
            _pf = float(_rp(cfg, _regime)["position_frac"])
            out[dstr] = {"recs": [(r["symbol"], r["final_score"]) for r in active],
                         "position_frac": _pf}
    return out


def _holdings_evolve(bt_result, dates: list[str]) -> dict[str, set[str]]:
    """从回测持仓快照推演每日持仓集（pos_snapshots 与 dates 对齐）。"""
    holdings_by_date: dict[str, set[str]] = {}
    snaps = bt_result.positions_by_date
    # P：两列表长度不一致时静默 zip 截断会持仓错位——直接报错暴露问题
    if len(snaps) != len(dates):
        raise RuntimeError(f"持仓快照 {len(snaps)} 与日期 {len(dates)} 数量不一致")
    for d, snap in zip(dates, snaps):
        holdings_by_date[str(d)] = {s for s, q in snap.items() if q > 0}
    return holdings_by_date


@exclusive("backtest")
def run_replay_backtest(cfg: dict | None = None, start: str | None = None,
                        end: str | None = None, top_k: int | None = None,
                        passes: int = 2, store=None):
    """全链路回放回测（决策路径 = 实盘）。返回 BacktestResult。"""
    from aiq.backtest.engine import run_backtest as bt_engine
    from aiq.data.industry import load_industry_map
    from aiq.features.pipeline import (load_sentiment_by_date, build_market_state,
                                       compute_features_bulk)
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
    # P（重写）：数据准备单点（backtest/replay 共享 bt_data.prepare_bt_data）——
    # 原 replay 复制段缺 benchmark 注入（000300 不在 instrument 表 → 指数相对收益
    # 列缺失 → 预测 KeyError，audit HIGH bug 在回放路径的残留）且重复查情绪两次。
    from aiq.pipeline.bt_data import prepare_bt_data
    prep = prepare_bt_data(store, cfg, start, end, dv, tag="replay", prog=prog)
    bars_by_symbol, fund_by_symbol = prep["bars_by_symbol"], prep["fund_by_symbol"]
    features, index_bars = prep["features"], prep["index_bars"]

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
                                       agent_by_date, holdings_by_date, board_map,
                                       index_bars, bars_by_symbol)
        n_sig_days = len(signals)
        # P（2026-08-10 qlib 式组合）：目标持仓数缺省取 signals.top_k_recommend
        # （分散 40——候选 40 只、max_drop 5 限换手）
        _top_k = top_k if top_k is not None else int(
            (cfg.get("signals") or {}).get("top_k_recommend", 5))
        # P（审查 P2 修复）：事件卖出接线（news_scores 已 as-of 聚合——实盘
        # apply_risk_rules 有新闻情绪≤-0.4 强利空卖出，回测缺失则系统性偏乐观）
        result = bt_engine(cfg=cfg, signals=signals, bars_lookup=bars_by_symbol,
                           benchmark=bars_by_symbol.get(cfg["backtest"]["benchmark"]),
                           top_k=_top_k, run_id=registry.gen_run_id(),
                           news_by_date=news_scores or None)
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
