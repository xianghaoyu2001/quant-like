"""绩效指标数值断言测试（P3-6）。"""

from __future__ import annotations

import numpy as np
import pytest

from aiq.backtest.metrics import compute_metrics


def test_metrics_numeric_values():
    """构造已知净值/成交序列，断言指标数值。"""
    equity = np.array([1_000_000.0, 1_100_000.0, 1_100_000.0, 990_000.0, 1_020_000.0])
    trades = [{"pnl": 1000.0}, {"pnl": -500.0}, {"pnl": 1500.0}, {"pnl": -200.0}]
    m = compute_metrics(equity, trades)
    assert m["total_return"] == pytest.approx(0.02)
    assert m["n_trades"] == 4
    assert m["win_rate"] == pytest.approx(0.5)
    assert m["max_drawdown"] == pytest.approx(990_000.0 / 1_100_000.0 - 1)
    assert m["profit_factor"] == pytest.approx(2500.0 / 700.0)
    # 年化收益：4 个交易日 → 252/4 年
    assert m["annual_return"] == pytest.approx(1.02 ** (252 / 4) - 1, rel=1e-6)


def test_metrics_benchmark_excess():
    equity = np.array([1_000_000.0, 1_100_000.0])
    bench = np.array([100.0, 90.0])
    m = compute_metrics(equity, [], benchmark=bench)
    assert m["benchmark_return"] == pytest.approx(-0.10)
    assert m["excess_return"] == pytest.approx(0.10 - (-0.10))
