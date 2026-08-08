"""回测/模拟盘绩效指标。"""

from __future__ import annotations

import math

import numpy as np


def compute_metrics(equity: np.ndarray, trades: list[dict],
                    benchmark: np.ndarray | None = None,
                    rf: float = 0.02) -> dict:
    """equity/benchmark 为等间隔净值序列（首值为初始资金/基准初值）。
    P：基准收益独立于策略净值计算——0 信号回测（空仓）也应报告基准涨跌。"""
    m: dict = {}
    if benchmark is not None and len(benchmark) >= 2:
        bench = np.asarray(benchmark, dtype=float)
        m["benchmark_return"] = float(bench[-1] / bench[0] - 1)
    if len(equity) < 2:
        return m
    equity = np.asarray(equity, dtype=float)
    rets = np.diff(equity) / equity[:-1]

    m["total_return"] = float(equity[-1] / equity[0] - 1)
    n_years = (len(equity) - 1) / 252.0
    m["annual_return"] = float((equity[-1] / equity[0]) ** (1 / n_years) - 1) if n_years > 0 else 0.0
    m["annual_vol"] = float(np.std(rets, ddof=1) * math.sqrt(252)) if len(rets) > 1 else 0.0
    vol = m["annual_vol"]
    m["sharpe"] = float((m["annual_return"] - rf) / vol) if vol > 1e-9 else 0.0

    peak = np.maximum.accumulate(equity)
    dd = equity / peak - 1.0
    m["max_drawdown"] = float(dd.min())
    m["max_drawdown_date"] = int(np.argmin(dd)) if len(dd) else None

    pnls = [t.get("pnl") for t in trades if t.get("pnl") is not None]
    wins = [p for p in pnls if p > 0]
    m["n_trades"] = len(trades)
    m["win_rate"] = float(len(wins) / len(pnls)) if pnls else 0.0
    m["avg_pnl"] = float(np.mean(pnls)) if pnls else 0.0
    gross_win = sum(w for w in wins)
    gross_loss = abs(sum(p for p in pnls if p < 0))
    m["profit_factor"] = float(gross_win / gross_loss) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)

    if benchmark is not None and len(benchmark) == len(equity):
        bench = np.asarray(benchmark, dtype=float)
        m["excess_return"] = m["total_return"] - m["benchmark_return"]
    return m
