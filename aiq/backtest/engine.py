"""事件驱动回测引擎。

成交时序（防未来函数）：
  - T 收盘：根据 T 及之前的数据生成目标组合（信号/评分）。
  - T+1 开盘：按 T+1 的开盘价、涨跌停、停牌状态撮合。
  - 每日收盘：按收盘价标记市值，记录净值曲线。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from aiq.backtest.broker import BarInfo, BrokerAccount, BrokerConfig
from aiq.backtest.metrics import compute_metrics

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    run_id: str
    equity_curve: list[float]
    dates: list[str]
    trades: list[dict]
    positions_by_date: list[dict]
    metrics: dict
    benchmark_curve: list[float] | None = None


def _top_k_weights(candidates: list[tuple[str, float]], k: int,
                   min_score: float | None = None) -> dict[str, float]:
    """等权选取评分前 k 的标的。candidates: [(symbol, score)]"""
    ranked = sorted(candidates, key=lambda x: x[1], reverse=True)
    if min_score is not None:
        ranked = [c for c in ranked if c[1] >= min_score]
    picked = [c[0] for c in ranked[:k]]
    if not picked:
        return {}
    w = 1.0 / len(picked)
    return {s: w for s in picked}


def _closes_by_date(positions: dict, bars_lookup: dict[str, pd.DataFrame],
                    date: str) -> dict[str, float]:
    """按日期取持仓股收盘价（用于净值标记）。"""
    out = {}
    for sym in positions:
        df = bars_lookup.get(sym)
        if df is None or df.empty:
            continue
        m = df["trade_date"].astype(str) == date
        if m.any():
            out[sym] = float(df.loc[m, "close"].iloc[0])
    return out


def run_backtest(cfg: dict, signals: dict[str, list[tuple[str, float]]],
                 bars_lookup: dict[str, pd.DataFrame],
                 benchmark: pd.DataFrame | None = None,
                 top_k: int = 5, min_score: float | None = None,
                 run_id: str = "bt", max_position: float = 0.3,
                 trade_dates: list[str] | None = None,
                 target_provider=None, rebalance_threshold: float = 0.05) -> BacktestResult:
    """signals: {date: [(symbol, score), ...]}（日期按升序处理）。
    bars_lookup: {symbol: DataFrame(trade_date, open, close, high, low, limit_up, limit_down, suspended)}
    target_provider: 可选 Callable[[date], {symbol: weight}]，提供每日目标权重（RL 回测用）；
        缺省时按 signals 等权 top-k 计算。target 与当前持仓市值差额超过
        rebalance_threshold（占总资产比例）才调仓。
    """
    broker = BrokerAccount(BrokerConfig(**{k: cfg[k] for k in
                                           ("initial_capital", "commission_rate", "min_commission",
                                            "stamp_tax_rate", "transfer_fee_rate", "slippage")}))
    decision_dates = sorted(signals.keys())

    bar_frames: dict[str, dict[str, dict]] = {}
    for sym, df in bars_lookup.items():
        if df is None or df.empty:
            continue
        df = df.copy()
        df["trade_date"] = df["trade_date"].astype(str)
        bar_frames[sym] = df.set_index("trade_date").to_dict("index")

    def _bar(symbol: str, date: str) -> BarInfo:
        b = bar_frames.get(symbol, {}).get(date)
        if not b:
            return BarInfo(open=np.nan, suspended=True)
        return BarInfo(open=float(b.get("open") or b.get("close")),
                       limit_up=float(b["limit_up"]) if pd.notna(b.get("limit_up")) else None,
                       limit_down=float(b["limit_down"]) if pd.notna(b.get("limit_down")) else None,
                       suspended=bool(b.get("suspended", False)))

    equity_curve: list[float] = []
    dates_out: list[str] = []
    all_trades: list[dict] = []
    pos_snapshots: list[dict] = []
    # 决策日 → 执行日映射（T 信号，T+1 首个交易日成交；末日无执行日则不成交）
    if trade_dates is None:
        all_dates: set[str] = set()
        for df in bars_lookup.values():
            if df is not None and not df.empty:
                all_dates.update(df["trade_date"].astype(str))
        trade_dates = sorted(all_dates)
    # P（2026-08-04 审计 B#5/#6）：主循环按交易日推进——每个交易日都估值标记净值
    # （旧实现只在决策执行日标记 → 曲线稀疏 → metrics 年化/夏普按 252/len 指数放大）；
    # 再平衡目标用执行日市值（旧实现 total_asset({}) 按 avg_cost 估值 → 浮盈被当
    # 现金、组合不复合）。
    signal_of_exec = {i + 1: d for i, d in enumerate(trade_dates[:-1]) if d in signals}
    for i, date in enumerate(trade_dates):
        T = signal_of_exec.get(i)  # 当日要执行的信号日（None=纯估值日）
        if T is not None:
            if target_provider is not None:
                target = target_provider(T, broker)
            else:
                target = _top_k_weights(signals[T], top_k, min_score)
            exec_date = date
            closes = _closes_by_date(broker.positions, bars_lookup, exec_date)
            total = broker.total_asset(closes)
            threshold_v = rebalance_threshold * total
            for sym in set(broker.positions.keys()) - set(target.keys()):
                bar = _bar(sym, exec_date)
                if bar.suspended or np.isnan(bar.open):
                    continue
                pos = broker.positions.get(sym)
                if pos and pos.available_qty > 0:
                    t = broker.sell(exec_date, sym, pos.available_qty, bar)
                    if t:
                        all_trades.append(t.__dict__)
            for sym, w in target.items():
                bar = _bar(sym, exec_date)
                if bar.suspended or np.isnan(bar.open):
                    continue
                price = bar.open
                if not price or price <= 0:
                    continue
                cur = broker.positions.get(sym)
                cur_val = cur.qty * price if cur else 0.0
                diff_val = total * min(w, max_position) - cur_val
                if abs(diff_val) < threshold_v:
                    continue
                if diff_val > 0:
                    t = broker.buy(exec_date, sym, diff_val / price, bar)
                else:
                    qty = min(int(-diff_val / price), cur.available_qty if cur else 0)
                    t = broker.sell(exec_date, sym, qty, bar)
                if t:
                    all_trades.append(t.__dict__)
            broker.next_day()
        # 每日收盘估值（含非执行日——空仓也标记，0 信号路径可对照）
        closes = _closes_by_date(broker.positions, bars_lookup, date)
        equity_curve.append(broker.total_asset(closes))
        dates_out.append(date)
        pos_snapshots.append({s: p.qty for s, p in broker.positions.items()})

    bench_curve = None
    if benchmark is not None and not benchmark.empty:
        bm = benchmark.copy()
        bm["trade_date"] = bm["trade_date"].astype(str)
        # P：0 信号路径（空仓）也用整窗基准曲线——空仓躲跌/踏空是有价值对照
        bm = bm[bm["trade_date"].isin(dates_out if dates_out else trade_dates)]\
            .sort_values("trade_date")
        if len(bm) >= 2:
            bench_curve = bm["close"].astype(float).tolist()
            if dates_out:
                bench_curve = bench_curve[:len(equity_curve)]

    metrics = compute_metrics(np.array(equity_curve), all_trades,
                              np.array(bench_curve) if bench_curve else None)
    return BacktestResult(run_id=run_id, equity_curve=equity_curve, dates=dates_out,
                          trades=all_trades, positions_by_date=pos_snapshots,
                          metrics=metrics, benchmark_curve=bench_curve)
