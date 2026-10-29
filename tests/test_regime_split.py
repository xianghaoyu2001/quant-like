"""2026-10-28 回归：牛熊分段统计必须是"链式日收益 + 只统计有效窗口"。

口径：有效窗口首日没有可计算的前一日收益 → 不计入任一分段；
因此 各段 days 之和 == 有效交易日数 - 1。"""

from __future__ import annotations

import pytest

from aiq.pipeline.backtest import _regime_split_stats


def _mk():
    dates = ["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]
    # 日收益: +10%, -4.55%, +10%, -4.76%
    equity = [1.0, 1.10, 1.05, 1.155, 1.10]
    seg = {"2026-01-02": "bull", "2026-01-05": "bull", "2026-01-06": "bear",
           "2026-01-07": "bull", "2026-01-08": "bear"}
    return dates, equity, seg


def test_chain_returns_and_days_sum_to_window():
    dates, equity, seg = _mk()
    out = _regime_split_stats(dates, equity, seg)
    # 01-02 是首日，无前一日收益，不计入；bull = 01-05, 01-07
    assert out["bull"]["days"] == 2
    assert out["bull"]["ret"] == pytest.approx((1.10 / 1.0) * (1.155 / 1.05) - 1, rel=1e-9)
    assert out["bear"]["days"] == 2
    assert out["bear"]["ret"] == pytest.approx((1.05 / 1.10) * (1.10 / 1.155) - 1, rel=1e-9)
    assert out["bull"]["days"] + out["bear"]["days"] == len(dates) - 1


def test_effective_start_filters_warmup():
    dates, equity, seg = _mk()
    out = _regime_split_stats(dates, equity, seg, effective_start="2026-01-06")
    # 只统计 01-06 之后的日收益：bull 1 天（01-07）、bear 2 天（01-06, 01-08）
    assert out["bull"]["days"] == 1
    assert out["bull"]["ret"] == pytest.approx(1.155 / 1.05 - 1, rel=1e-9)
    assert out["bear"]["days"] == 2
    assert out["bear"]["ret"] == pytest.approx((1.05 / 1.10) * (1.10 / 1.155) - 1, rel=1e-9)


def test_empty_when_no_dates_after_start():
    dates, equity, seg = _mk()
    assert _regime_split_stats(dates, equity, seg, effective_start="2099-01-01") == {}
