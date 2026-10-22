"""审计 D P1-5 回归（2026-10-22）：warmup 平盘段不得吃进年化/波动/夏普。

生产实证：`bt_data` 预热 200 天，引擎的 `trade_dates` 覆盖整段 → 曲线上是
"全现金平盘"前缀（380 点里 133 点 = 35%），旧 `compute_metrics` 直接按
`len(equity)` 年化 → 年化被系统性低估 ~1.4 倍、波动 ~0.6 倍（run 之间不可比）。

本文件构造 300 天日线：前 200 天无信号（净值恒为初始资金），后 100 天正常交易，
锁定三件事：
1. warmup 自动识别（以首个成交日为界）并写进 `BacktestResult.warmup_days`；
2. 报告指标 == 直接对有效窗口算的指标（等价性，证明平盘段没进分子/分母）；
3. 旧口径（含 warmup）显著失真，且 `backtest.warmup_days` 可显式覆盖。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aiq.backtest.engine import run_backtest
from aiq.backtest.metrics import compute_metrics

N_DAYS = 300
WARMUP_END = 200          # 前 200 天无信号 = warmup 平盘段
SYMS = ["600001", "600002", "600003", "600004"]
CFG = {"backtest": {"initial_capital": 1_000_000.0, "commission_rate": 0.00025,
                    "min_commission": 5.0, "stamp_tax_rate": 0.0005,
                    "transfer_fee_rate": 0.00001, "slippage": 0.001},
       "risk_rules": {"enabled": False}}


def _dates(n: int = N_DAYS) -> list[str]:
    return pd.bdate_range("2024-01-02", periods=n).strftime("%Y-%m-%d").tolist()


def _bars(dates: list[str]) -> dict[str, pd.DataFrame]:
    """确定性伪随机日线（日波动 ~1%，年化漂移 ~46%；无停牌/涨跌停约束）。"""
    out = {}
    for i, sym in enumerate(SYMS):
        rng = np.random.default_rng(700 + i)
        p = np.round(10.0 * np.cumprod(1.0 + rng.normal(0.0015, 0.010, len(dates))), 4)
        out[sym] = pd.DataFrame({
            "symbol": sym, "trade_date": dates, "open": p, "close": p,
            "high": p * 1.02, "low": p * 0.98,
            "limit_up": p * 1.5, "limit_down": p * 0.5, "suspended": 0})
    return out


def _signals(dates: list[str]) -> dict:
    """第 200 天起每 5 天一个决策（2 只候选，各 25% 仓位）——留出 20 期成交。"""
    sig = {}
    for i in range(WARMUP_END, len(dates), 5):
        sig[dates[i]] = {"recs": [(SYMS[0], 0.90), (SYMS[1], 0.80)],
                         "position_frac": 0.25, "max_positions": 4,
                         "max_frac": 0.30}
    return sig


def _run(cfg: dict | None = None):
    dates = _dates()
    return run_backtest(cfg or CFG, _signals(dates), _bars(dates),
                        top_k=5, trade_dates=dates)


def test_warmup_detected_from_first_trade_date():
    res = _run()
    assert res.trades, "构造数据应至少成交一笔"
    first_ts = str(res.trades[0]["ts"])
    i0 = res.dates.index(first_ts)
    # warmup = 首个成交日之前的点数（保留 1 个锚点，让首笔成交当日收益进窗口）
    assert res.warmup_days == i0 - 1 == WARMUP_END
    # 平盘前缀：前 201 点净值完全相同（全现金）
    prefix = np.round(np.asarray(res.equity_curve[:WARMUP_END + 1], dtype=float), 6)
    assert len(set(prefix.tolist())) == 1


def test_warmup_not_in_annualized_metrics():
    res = _run()
    m = res.metrics
    eq = np.asarray(res.equity_curve, dtype=float)
    w = res.warmup_days

    assert m["warmup_days"] == w
    assert m["effective_start"] == res.dates[w]
    assert m["effective_days"] == len(eq) - w - 1
    assert m["effective_days"] < 120            # 只有后 100 天是有效样本

    # 等价性：报告指标 == 直接对有效窗口算的指标（平盘段完全没参与）
    ref = compute_metrics(eq[w:], res.trades, dates=res.dates[w:])
    for k in ("total_return", "annual_return", "annual_vol", "sharpe",
              "max_drawdown"):
        assert m[k] == pytest.approx(ref[k]), k

    # 旧口径（含 200 天平盘）：年化被稀释、波动被压低 —— 不得再出现
    raw = compute_metrics(eq, res.trades, dates=res.dates)
    assert abs(raw["annual_return"]) < abs(m["annual_return"]) * 0.9, (
        f"含 warmup 年化 {raw['annual_return']:.2%} 未被稀释？")
    assert raw["annual_vol"] < m["annual_vol"] * 0.9, (
        f"含 warmup 波动 {raw['annual_vol']:.2%} 未被压低？")


def test_explicit_warmup_days_override():
    """`backtest.warmup_days` 可显式覆盖自动识别（自定义预热窗口时用）。"""
    import copy
    cfg = copy.deepcopy(CFG)
    cfg["backtest"]["warmup_days"] = 100
    res = _run(cfg)
    m = res.metrics
    assert res.warmup_days == 100
    assert m["warmup_days"] == 100
    assert m["effective_start"] == res.dates[100]
    assert m["effective_days"] == N_DAYS - 100 - 1
    # 与显式口径对照：直接对 [100:] 算必须一致
    ref = compute_metrics(np.asarray(res.equity_curve[100:], dtype=float),
                          res.trades, dates=res.dates[100:])
    assert m["sharpe"] == pytest.approx(ref["sharpe"])
    assert m["annual_return"] == pytest.approx(ref["annual_return"])
