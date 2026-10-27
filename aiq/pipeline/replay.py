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



logger = logging.getLogger(__name__)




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
        "WHERE n.publish_time>=? AND n.publish_time<=(?||'T23:59:59') "
          "AND s.model_version=(SELECT MAX(s2.model_version) FROM news_sentiment s2 "
          "WHERE s2.news_id=n.news_id)",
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
        "FROM agent_verdict WHERE ts>=? AND ts<=(?||'T23:59:59')",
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


def _asof_close(bars_lookup: dict[str, pd.DataFrame | None] | None, sym: str,
                d: str, cache: dict) -> float | None:
    """as-of（<= d）最后收盘价——回放侧没有实时快照，持仓市值用日线收盘近似。"""
    s = cache.get(sym)
    if s is None:
        b = (bars_lookup or {}).get(sym)
        if b is None or b.empty:
            cache[sym] = False
            return None
        bb = b.sort_values("trade_date")
        s = pd.Series(bb["close"].astype(float).to_numpy(),
                      index=bb["trade_date"].astype(str).str[:10].to_numpy())
        cache[sym] = s
    if s is False:
        return None
    try:
        sub = s.loc[s.index <= d]
        return float(sub.iloc[-1]) if len(sub) else None
    except Exception:  # noqa: BLE001
        return None


def _apply_portfolio_caps(recs: list[dict], holdings_meta: dict[str, dict],
                          industry_map: dict | None, cfg: dict, regime: str,
                          top_k: int) -> list[dict]:
    """回放侧组合约束（与实盘 AggregateStage 同源）：caps → 行业 TOP-K 配额。

    P（审计 D P1-11）：回放此前**完全不调** `enforce_portfolio_caps` /
    `enforce_topk_industry_cap` → "回放与实盘同源"只对决策链前半段成立：
    回测里没有"每行业 ≤2 只"硬配额，也没有行业 25% 市值上限，组合构造与实盘
    不同源（5 只全压一个行业也能成交）。

    ⚠️ `aiq/signals/risk_rules.py` 由他人并行修改：只 import 调用、不修改；
    签名不兼容或抛错时降级为"跳过该层"并告警，不阻断回放（宁可比实盘松，
    也不能把回放跑挂）。
    """
    sig = cfg.get("signals") or {}
    rules = dict(cfg.get("risk_rules") or {})
    try:
        from aiq.signals.regime import regime_params
        rules["max_positions"] = int(regime_params(cfg, regime)["max_positions"])
    except Exception as e:  # noqa: BLE001
        logger.warning("回放组合约束：regime max_positions 解析失败（用配置值）: %s", e)
    try:
        from aiq.signals.risk_rules import enforce_portfolio_caps
        recs = enforce_portfolio_caps(recs, holdings_meta, industry_map, rules)
    except TypeError as e:
        logger.warning("回放组合约束：enforce_portfolio_caps 签名变化，跳过该层: %s", e)
    except Exception as e:  # noqa: BLE001
        logger.warning("回放组合约束：enforce_portfolio_caps 失败，跳过该层: %s", e)
    max_per = int(sig.get("max_per_industry_topk", 2) or 2)
    try:
        from aiq.signals.risk_rules import enforce_topk_industry_cap
        try:
            recs = enforce_topk_industry_cap(recs, industry_map,
                                             max_per=max_per, top_k=int(top_k))
        except TypeError:
            # 旧签名 `(recs, industry_map, max_per, top_k)` 或更早的三参形式
            recs = enforce_topk_industry_cap(recs, industry_map, max_per)
    except Exception as e:  # noqa: BLE001
        logger.warning("回放组合约束：enforce_topk_industry_cap 失败，跳过该层: %s", e)
    return recs


def build_replay_signals(cfg: dict, store: SqliteStore, features: pd.DataFrame,
                         news_scores_by_date: dict, agent_by_date: dict,
                         holdings_by_date: dict[str, set[str]] | None = None,
                         board_map: dict[str, str] | None = None,
                         index_bars: pd.DataFrame | None = None,
                         bars_lookup: dict[str, pd.DataFrame | None] | None = None,
                         holdings_qty_by_date: dict[str, dict[str, int]] | None = None,
                         industry_map: dict | None = None) -> dict:
    """按日重建实盘路径信号（共享决策链 = 实盘 AggregateStage），返回 {date: {...}}。

    返回值每个决策日是一个 dict（供 backtest.engine 的 dict 路径消费）：
      recs        [(symbol, score)] 仅 **买入** 候选（按 final_score 降序）
      sells       [symbol] 卖出信号（组合约束/风控降级为 sell 的标的）
      held_scores {持仓 symbol: final_score}（"不卖高买低"比较用）
      position_frac / max_positions / max_frac（signals.sizing 单一实现）

    P（审计 D-5 卖出语义）：旧实现 `active = buy + sell` 全塞进 `recs` 且丢弃
    `action` → 引擎把卖出标的当买入候选，卖出被彻底忽略（回放丢了整条卖出腿）。
    P（审计 D P1-11 组合约束）：新增 `enforce_portfolio_caps` /
    `enforce_topk_industry_cap` 调用（见 `_apply_portfolio_caps`）。
    P（审计 D P1-4/P1-5 口径）：回测侧 position_frac 仍由 sizing 单一实现给出；
    引擎按 T-1 收盘资产定仓位、指标剔除 warmup。
    """
    from aiq.signals.decision import build_decision_chain
    out: dict[str, dict] = {}
    breadth_by_date = _breadth_by_date(bars_lookup or {}) if bars_lookup else {}
    if index_bars is not None and not index_bars.empty:
        index_bars = index_bars.sort_values("trade_date")
    _top_k = int((cfg.get("signals") or {}).get("top_k_recommend", 5))
    _close_cache: dict = {}
    for d, g in features.groupby("date", sort=True):
        dstr = str(d)[:10]
        ml = dict(zip(g["symbol"], g["score"].astype(float)))
        news = news_scores_by_date.get(dstr, {})
        agents = agent_by_date.get(dstr, {})
        holdings = (holdings_by_date or {}).get(dstr, set())
        held = {str(s).zfill(6) for s in holdings}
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

        recs, _regime = build_decision_chain(
            cfg, ml, g, news, agents, holdings, board_map, ib,
            snapshot=None, store=store, now=dstr, cycle_id=dstr,
            breadth_override=breadth_by_date.get(dstr),
            bars_provider=_asof_bars if bars_lookup else None,
              persist_regime=False)
        # P（审计 D P1-11）：回放也要过组合层约束（caps → 行业配额），
        # 与实盘 AggregateStage 的调用顺序一致。
        _held_qty = (holdings_qty_by_date or {}).get(dstr, {}) or {}
        _held_meta = {}
        for _s in held:
            _px = _asof_close(bars_lookup, _s, dstr, _close_cache)
            _held_meta[_s] = {"qty": int(_held_qty.get(_s) or 0) or 1,
                              "last_price": _px, "avg_cost": _px,
                              "buy_date": None, "peak_price": _px}
        recs = _apply_portfolio_caps(recs, _held_meta, industry_map, cfg, _regime,
                                     _top_k)
        # P（审计 D-5）：按 action 分流——卖出不得混进买入候选。
        buys = [(r["symbol"], float(r["final_score"])) for r in recs
                if r["action"] == "buy"]
        sells = [str(r["symbol"]).zfill(6) for r in recs if r["action"] == "sell"]
        if buys or sells:
            # P（2026-08-16 parity）：仓位语义单一实现 = signals.sizing（与实盘
            # AggregateStage 同源——regime 覆盖 + 熊市宽度减半），max_positions/
            # max_frac 一并传给引擎
            from aiq.signals.sizing import effective_sizing as _es
            _sz = _es(cfg, _regime, breadth_by_date.get(dstr))
            # 持仓当日分数（"不卖高买低"比较口径；被"已持仓不加仓"降级的持仓
            # 不在 buys 里，但 final_score 仍在——引擎据此决定是否让位）
            held_scores = {str(r["symbol"]).zfill(6): float(r["final_score"])
                           for r in recs if str(r["symbol"]).zfill(6) in held}
            out[dstr] = {"recs": buys, "sells": sells, "held_scores": held_scores,
                         "position_frac": _sz["position_frac"],
                         "max_positions": _sz["max_positions"],
                         "max_frac": _sz["max_frac"]}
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


def _holdings_qty_evolve(bt_result, dates: list[str]) -> dict[str, dict[str, int]]:
    """每日持仓 {symbol: qty}——组合约束按**市值占比**判定（行业 25% 上限）需要股数。"""
    out: dict[str, dict[str, int]] = {}
    snaps = bt_result.positions_by_date
    if len(snaps) != len(dates):
        raise RuntimeError(f"持仓快照 {len(snaps)} 与日期 {len(dates)} 数量不一致")
    for d, snap in zip(dates, snaps):
        out[str(d)] = {s: int(q) for s, q in snap.items() if q > 0}
    return out


def _holdings_diff_ratio(a: dict[str, set[str]] | None,
                         b: dict[str, set[str]] | None) -> float:
    """两遍持仓集的平均差异率（0~1）。

    2026-10-27 审计（t3 §6.1）：两遍迭代**不保证收敛**——pass2 用 pass1 的持仓
    做"已持仓不加仓"降级，但 pass2 的引擎从空仓起跑，被降级的买入永远买不到，
    于是 pass2 的持仓与 pass1 又不同。生产实测 P2 口径全年平均仅 1.5 只持仓 /
    最多 2 只 / 仓位 18.6%，所有 replay 收益结论都建立在这个未收敛的近似上。
    这里给出可观测的收敛判据，供调用方在未收敛时 WARNING 而不是静默。
    """
    if not a or not b:
        return 1.0
    days = set(a) | set(b)
    if not days:
        return 0.0
    tot = 0.0
    for d in days:
        sa, sb = a.get(d, set()), b.get(d, set())
        union = sa | sb
        tot += (len(union - sa) + len(union - sb)) / len(union) if union else 0.0
    return tot / len(days)


@exclusive("backtest")
def run_replay_all_profiles(cfg: dict | None = None, start: str | None = None,
                            end: str | None = None, top_k: int | None = None,
                            passes: int = 2, store=None) -> dict:
    """逐轨回放，返回 {profile: BacktestResult}（P1-2②）。

    两轨各有独立的模型时间线、风控参数与仓位档，**不能合并成一次全市场回放**。
    组合净值由调用方按 star 30% / main 70% 加权。
    """
    from aiq.profiles import profile_names

    cfg = cfg or load_config()
    return {pf: run_replay_backtest(cfg, start=start, end=end, top_k=top_k,
                                    passes=passes, store=store, profile=pf)
            for pf in profile_names(cfg)}


def run_replay_backtest(cfg: dict | None = None, start: str | None = None,
                        end: str | None = None, top_k: int | None = None,
                        passes: int = 2, store=None,
                        profile: str | None = None):
    """全链路回放回测（决策路径 = 实盘）。返回 BacktestResult。

    P1-2（2026-10-25 审查，已复核·证实）：**支持按轨回放**。旧实现完全没跟随
    2026-10-22 双轨改造——模型时间线不分轨（star/main 互相串用）、
    risk_rules/sizing/top_k 全用基础段（而基础段还停在已被 T4 否决的
    MA 止损 20 / 移动止盈 0.10 / 时间止损 30）→ 所有基于回放的参数结论
    都在验证一套生产已废弃的规则。
    """
    _boards: list[str] | None = None
    if profile:
        from aiq.profiles import profile_spec

        _boards = [str(b) for b in (profile_spec(cfg or load_config(), profile)
                                    .get("boards") or [])] or None
    from aiq.backtest.engine import run_backtest as bt_engine
    
    
                                       
    
    
    from aiq.pipeline.progress import write_progress as _wp

    cfg = cfg or load_config()
    if profile:
        from aiq.profiles import profile_cfg

        cfg = profile_cfg(cfg, profile)      # 本轨合并后的 signals/risk_rules/ml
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
    prep = prepare_bt_data(store, cfg, start, end, dv, tag="replay", prog=prog,
                           boards=_boards)
    bars_by_symbol = prep["bars_by_symbol"]
    features, index_bars = prep["features"], prep["index_bars"]

    # P0-1 walk-forward 模型回放
    # P0-5（2026-10-22）：回放必须看见**历史各代模型**（含已被新模型退役的旧代），
    # 否则时间线只剩最新一代 → 用最新模型回放全历史 = 前视偏差。
    # P1-2：按轨取模型时间线（不分轨会让两轨模型互相串用）
    # C7（2026-10-27 审计）：profile 标记 2026-10-23 才启用——严格按 profile 过滤会把
    # 历史窗口变成"无模型 → 无信号"（生产库实测近 1 年 223 个交易日只有 2 天有模型）。
    # 回放需要**历史各代模型**，故允许用 profile IS NULL 的旧代模型补齐更早历史段
    # （模型时间线内部会打 WARNING/INFO；结果 metrics 的 model_version 仍可追溯）。
    models = store.models_timeline("lgb", include_retired=True, profile=profile,
                                   include_null_profile_fallback=True)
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
    # P（审计 D P1-11）：行业映射——组合约束（每行业 ≤2 / 行业 25% 市值上限）
    # 需要它；取不到就降级为 None（行业层自动跳过，不阻断回放）。
    try:
        from aiq.data.industry import load_industry_map
        industry_map = load_industry_map(store)
    except Exception as e:  # noqa: BLE001
        logger.warning("回放行业映射加载失败（行业约束降级跳过）: %s", e)
        industry_map = None
    bt_cfg = cfg["backtest"]
    holdings_by_date: dict[str, set[str]] | None = None
    holdings_qty_by_date: dict[str, dict[str, int]] | None = None
    result = None
    _converged = False
    _diff = 1.0
    _prev_hold: dict[str, set[str]] | None = None
    _n_passes = max(1, passes)
    for i in range(_n_passes):
        prog("信号", 60 + 10 * i, f"重建实盘信号（第 {i + 1} 遍）")
        signals = build_replay_signals(cfg, store, features, news_scores,
                                       agent_by_date, holdings_by_date, board_map,
                                       index_bars, bars_by_symbol,
                                       holdings_qty_by_date=holdings_qty_by_date,
                                       industry_map=industry_map)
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
        _new_hold = _holdings_evolve(result, result.dates)
        # 2026-10-27 审计（t3 §6.1）：可观测收敛判据——两遍持仓集差异率 <1% 视为收敛。
        # 未收敛时必须 WARNING（旧实现静默返回未收敛结果，导致"2 只票/18.6% 仓位"
        # 的近似被当作策略收益）。
        _diff = _holdings_diff_ratio(_prev_hold, _new_hold) if _prev_hold else 1.0
        _converged = bool(_prev_hold is not None and _diff < 0.01)
        holdings_by_date = _new_hold
        holdings_qty_by_date = _holdings_qty_evolve(result, result.dates)
        logger.info("回放第 %d/%d 遍：%d 个决策日有信号，成交 %d 笔，"
                    "平均持仓 %.2f 只，与上一遍差异 %.1f%%%s（warmup %d 点）",
                    i + 1, _n_passes, n_sig_days, len(result.trades),
                    (sum(len(v) for v in holdings_by_date.values())
                     / max(1, len(holdings_by_date))),
                    _diff * 100.0, "  → 已收敛" if _converged else "",
                    getattr(result, "warmup_days", 0))
        _prev_hold = _new_hold
        if _converged:
            break
    if not _converged and _n_passes > 1:
        logger.warning(
            "回放两遍迭代**未收敛**（持仓差异 %.1f%%）：pass2 的引擎从空仓起跑，"
            "pass1 的持仓只用来做『已持仓不加仓』降级 → 被降级的买入在 pass2 永远"
            "买不到。本结果仍是近似，收益/仓位可能系统性偏低；"
            "建议 --passes 3~4，或按审计建议改『相邻两遍 positions 收敛才停』。",
            _diff * 100.0)
    prog("落库", 90, "回放结果落库")

    run_id = result.run_id
    curve = {"dates": [str(d) for d in result.dates],
             "equity": [float(v) for v in result.equity_curve],
             "bench": [float(v) for v in (result.benchmark_curve or [])]}
    meta = {"mode": "full_replay", "timeline": timeline,
            "news_days": n_news_days, "agent_days": n_agent_days,
            "passes": _n_passes, "top_k": top_k,
            "replay_converged": _converged,
            "replay_last_pass_diff": round(_diff, 4),
            "warmup_days": getattr(result, "warmup_days", 0),
            "industry_caps": industry_map is not None}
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
