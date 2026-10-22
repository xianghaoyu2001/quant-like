"""绩效指标口径测试（2026-10-22 审计 D：P1-5 / P1-6 修复后）。

旧测试的期望值本身就是错的，已按正确口径重写：
- 旧 `test_metrics_numeric_values` 用 **4 天**数据断言
  `annual_return == 1.02**(252/4) - 1`（≈ +428%）——把"短窗口年化爆炸"锁成期望。
  现口径：有效窗口 < 60 交易日不出年化/波动/夏普（键缺失 + `metrics_status` 标注）。
- 旧夏普 = `(几何 CAGR - rf) / 年化波动`（两口径混用，生产实测偏差最高 119% 且
  翻转符号）。现口径：`mean(日超额)/std(日超额, ddof=1)*sqrt(252)`。
- 旧 `max_drawdown_date` 是数组下标。现口径：ISO 日期字符串。
- 新增 warmup 剔除：`warmup_days` 之前不计入任何指标，并报
  `effective_start` / `effective_end` / `effective_days`。
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from aiq.backtest.metrics import compute_metrics

RF = 0.02


def _dates(n: int) -> list[str]:
    import pandas as pd
    return pd.bdate_range("2024-01-02", periods=n).strftime("%Y-%m-%d").tolist()


def _curve(rets: np.ndarray, initial: float = 1_000_000.0) -> np.ndarray:
    return initial * np.concatenate([[1.0], np.cumprod(1.0 + np.asarray(rets))])


def test_short_window_has_no_annualized_metrics():
    """4 个交易日：不出年化/波动/夏普（防 252/4 外推爆炸），但回撤与交易统计照报。"""
    equity = np.array([1_000_000.0, 1_100_000.0, 1_100_000.0, 990_000.0, 1_020_000.0])
    dates = _dates(len(equity))
    trades = [{"pnl": 1000.0}, {"pnl": -500.0}, {"pnl": 1500.0}, {"pnl": -200.0}]
    m = compute_metrics(equity, trades, dates=dates)

    assert m["total_return"] == pytest.approx(0.02)
    assert m["n_trades"] == 4
    assert m["win_rate"] == pytest.approx(0.5)
    assert m["max_drawdown"] == pytest.approx(990_000.0 / 1_100_000.0 - 1)
    assert m["profit_factor"] == pytest.approx(2500.0 / 700.0)
    assert m["max_drawdown_date"] == "2024-01-05"          # ISO 日期，不是下标
    assert m["effective_days"] == 4
    assert m["effective_start"] == dates[0]
    # 短窗口不出年化指标
    for k in ("annual_return", "annual_vol", "sharpe"):
        assert k not in m, f"短窗口不应出 {k}"
    assert "short_window" in m["metrics_status"]


def test_annual_return_is_geometric_and_sharpe_is_arithmetic():
    """120 个交易日：年化 = 几何 CAGR；夏普 = 算术日超额均值口径（与旧口径显著不同）。"""
    rets = np.array([0.01, -0.005] * 60)
    equity = _curve(rets)
    dates = _dates(len(equity))
    m = compute_metrics(equity, [], dates=dates)

    n_years = len(rets) / 252.0
    exp_ann = (equity[-1] / equity[0]) ** (1.0 / n_years) - 1.0
    exp_vol = float(np.std(rets, ddof=1) * math.sqrt(252))
    excess = rets - RF / 252.0
    exp_sharpe = float(np.mean(excess) / np.std(excess, ddof=1) * math.sqrt(252))
    old_sharpe = (exp_ann - RF) / exp_vol        # 旧口径（CAGR/波动混用）

    assert m["annual_return"] == pytest.approx(exp_ann)
    assert m["annual_vol"] == pytest.approx(exp_vol)
    assert m["sharpe"] == pytest.approx(exp_sharpe)
    # 与旧口径分离：不是"恰好相等"，而是明确不同（旧口径把两者混用）
    assert abs(m["sharpe"] - old_sharpe) > 0.5
    assert m["max_drawdown_date"] in dates


def test_warmup_excluded_equals_active_window():
    """剔除 warmup 后的指标 == 直接对有效窗口算的指标（等价性）。"""
    rets = np.array([0.002 if i % 3 else -0.001 for i in range(120)])
    active = _curve(rets)
    warmup_len = 80
    equity = np.concatenate([np.full(warmup_len, 1_000_000.0), active])
    dates = _dates(len(equity))

    m_all = compute_metrics(equity, [], warmup_days=warmup_len, dates=dates)
    m_act = compute_metrics(active, [], dates=dates[warmup_len:])
    for k in ("total_return", "annual_return", "annual_vol", "sharpe", "max_drawdown"):
        assert m_all[k] == pytest.approx(m_act[k]), k
    assert m_all["warmup_days"] == warmup_len
    assert m_all["effective_start"] == dates[warmup_len]
    assert m_all["effective_days"] == len(active) - 1

    # 不剔除 → 平盘段稀释年化、压低波动（这正是审计实测的偏差方向）
    m_raw = compute_metrics(equity, [], dates=dates)
    assert abs(m_raw["annual_return"]) < abs(m_all["annual_return"]) * 0.8
    assert m_raw["annual_vol"] < m_all["annual_vol"]


def test_max_drawdown_date_iso_without_dates_is_none():
    """没有日期序列时不编造日期（旧实现返回数组下标，写进 metrics_json 无法解读）。"""
    equity = np.array([1_000_000.0, 900_000.0] + [950_000.0] * 70)
    m = compute_metrics(equity, [])
    assert m["max_drawdown"] == pytest.approx(900_000.0 / 1_000_000.0 - 1.0)
    assert m["max_drawdown_date"] is None
    assert m["annual_return"] is not None      # 70 个交易日 ≥ 60 → 出年化


def test_metrics_benchmark_excess():
    equity = np.array([1_000_000.0, 1_100_000.0])
    bench = np.array([100.0, 90.0])
    m = compute_metrics(equity, [], benchmark=bench)
    assert m["benchmark_return"] == pytest.approx(-0.10)
    assert m["excess_return"] == pytest.approx(0.10 - (-0.10))


def test_metrics_vacuous_curve_still_reports_benchmark():
    """曲线不足两点（0 信号/空曲线）也要能对照基准涨跌。"""
    m = compute_metrics(np.array([1_000_000.0]), [], benchmark=np.array([100.0, 95.0]))
    assert m["benchmark_return"] == pytest.approx(-0.05)
    assert "total_return" not in m
