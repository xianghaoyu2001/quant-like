"""Triple-barrier 标签（2026-10-23，任务 B）。

语义边界（与 aiq/ml/labels.py 的模块注释一致，本文件把它们变成可执行契约）：
  * 持有窗口 = **h+1 根 bar**（p+1 … p+1+h），入场 open[p+1]，未触轨时出场
    close[p+1+h] —— 因此"宽屏障"下必须与 forward_returns **逐位相等**。
  * 触价用 bar 的 high/low 与"从入场价投影的固定价位"比较。
  * 同日双触 → 保守记 -1、按下轨成交、barrier="both"。
  * 停牌/无量 bar 不参与触价判定；时间止损平仓价顺延到窗口内最后一根可交易 bar。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aiq.ml.labels import forward_returns, triple_barrier_labels


def _bars(rows: list[tuple], dates: list[str] | None = None,
          symbol: str = "600000") -> dict[str, pd.DataFrame]:
    """rows: [(open, high, low, close, volume), ...] → {symbol: 日线}。"""
    n = len(rows)
    if dates is None:
        dates = pd.bdate_range("2025-01-02", periods=n).strftime("%Y-%m-%d").tolist()
    return {symbol: pd.DataFrame({
        "symbol": symbol, "trade_date": dates,
        "open": [r[0] for r in rows], "high": [r[1] for r in rows],
        "low": [r[2] for r in rows], "close": [r[3] for r in rows],
        "volume": [r[4] for r in rows],
    })}


def _features(dates: list[str], symbol: str = "600000") -> pd.DataFrame:
    return pd.DataFrame({"symbol": symbol, "date": dates})


def _run(rows, h, up, dn, cost_rate=0.0, decision_idx=0):
    """在给定路径上只对第 decision_idx 个 bar 出标签（其余行不用）。"""
    n = len(rows)
    dates = pd.bdate_range("2025-01-02", periods=n).strftime("%Y-%m-%d").tolist()
    bars = _bars(rows, dates)
    feats = _features([dates[decision_idx]])
    ret, lab, bar = triple_barrier_labels(bars, feats, h, up, dn, cost_rate=cost_rate)
    return float(ret[0]), int(lab[0]), str(bar[0]), bars, dates


# 基准路径：bar0 为决策日（close=100），bar1 以 open=100 入场。
_BASE_HEAD = [(100.0, 100.5, 99.5, 100.0, 1e6),      # bar0 决策日
              (100.0, 101.0, 99.0, 100.5, 1e6)]      # bar1 入场日（未触轨）


# ---------------------------------------------------------------- 四种路径

def test_path_up_hit_first():
    """先止盈：bar2 触及 +10%（112），bar3 之后才跌到 -8%（92）。"""
    rows = _BASE_HEAD + [
        (100.5, 112.0, 99.5, 111.0, 1e6),    # bar2：high 触 110
        (111.0, 112.0, 88.0, 90.0, 1e6),     # bar3：low 早已破 92，但 up 先到
        (90.0, 91.0, 89.0, 90.0, 1e6),       # bar4（h=3 时窗口末根）
    ]
    ret, lab, bar, _, _ = _run(rows, h=3, up=0.10, dn=0.08)
    assert bar == "up" and lab == 1
    # 上轨成交价 = 入场价 ×(1+up) = 110
    assert ret == pytest.approx(110.0 / 100.0 - 1.0)


def test_path_dn_hit_first():
    """先止损：bar2 触及 -8%（92），bar3 之后才冲上 +10%（110）。

    日间收盘涨跌幅刻意压在 ±21% 以内——否则会触发持有期除权守卫（见
    test_hold_period_jump_guard_nan），标签被置 NaN。
    """
    rows = _BASE_HEAD + [
        (100.5, 101.0, 88.0, 90.0, 1e6),     # bar2：low 触 92（k=1）
        (90.0, 112.0, 89.5, 100.0, 1e6),     # bar3：high 破 110，但 dn 已先触
        (100.0, 101.0, 99.0, 100.0, 1e6),    # bar4
    ]
    ret, lab, bar, _, _ = _run(rows, h=3, up=0.10, dn=0.08)
    assert bar == "dn" and lab == -1
    assert ret == pytest.approx(92.0 / 100.0 - 1.0)


def test_hold_period_jump_guard_nan():
    """持有窗口内出现 |单日收益|>21% 的跳变（除权/污染）→ NaN，与 forward_returns 同守卫。"""
    rows = _BASE_HEAD + [
        (105.0, 130.0, 104.0, 128.0, 1e6),   # bar2：相对 bar1 收盘 +27.4% → 污染
        (128.0, 129.0, 126.0, 127.0, 1e6),
        (127.0, 128.0, 125.0, 126.0, 1e6),
    ]
    ret, lab, bar, _, _ = _run(rows, h=3, up=0.10, dn=0.08)
    assert np.isnan(ret) and lab == 0 and bar == "none"


def test_path_no_touch_time_stop_matches_forward_return():
    """都没触 → 时间止损；且与 forward_returns 的 ret_fwd **完全相同**。"""
    rows = _BASE_HEAD + [
        (100.5, 109.0, 93.5, 105.0, 1e6),
        (105.0, 108.0, 94.0, 104.0, 1e6),
        (104.0, 107.0, 95.0, 103.0, 1e6),    # bar4 = 窗口末根
    ]
    ret, lab, bar, bars, dates = _run(rows, h=3, up=0.10, dn=0.08)
    assert bar == "time" and lab == 0
    assert ret == pytest.approx(103.0 / 100.0 - 1.0)   # close[p+1+h] = close[4]

    # 与 forward_returns 逐位一致（h+1 根 bar 口径的硬证据）
    _dates, sym_ret, _vol = forward_returns(bars, 3)["600000"]
    assert float(sym_ret[0]) == pytest.approx(ret, abs=1e-12)


def test_path_same_bar_double_touch_is_conservative():
    """同日同时触及上下轨 → 无法判先后，保守记 -1、按 dn 成交、barrier="both"。"""
    rows = _BASE_HEAD + [
        (100.5, 101.0, 99.0, 100.0, 1e6),
        (100.0, 115.0, 85.0, 100.0, 1e6),    # bar2：high≥110 且 low≤92
        (100.0, 101.0, 99.0, 100.0, 1e6),
    ]
    ret, lab, bar, _, _ = _run(rows, h=3, up=0.10, dn=0.08)
    assert bar == "both" and lab == -1
    assert ret == pytest.approx(92.0 / 100.0 - 1.0)


# ---------------------------------------------------------------- 语义边界

def test_wide_barriers_equal_forward_return():
    """屏障放到极宽（±99%）→ 永不触轨，ret 必须与 forward_returns 完全相等。

    这是"h+1 根 bar"口径的核心回归：任何 off-by-one 都会让两者不等。
    """
    rng = np.random.default_rng(4)
    n = 40
    dates = pd.bdate_range("2025-01-02", periods=n).strftime("%Y-%m-%d").tolist()
    price = 50 * np.cumprod(1 + rng.normal(0.001, 0.02, n))
    rows = [(price[i] * 0.998, price[i] * 1.03, price[i] * 0.97, price[i], 1e6)
            for i in range(n)]
    bars = _bars(rows, dates)
    feats = _features(dates[:-8])            # 前 32 天都能出标签
    ret, lab, bar = triple_barrier_labels(bars, feats, 5, 0.99, 0.99)
    _d, sym_ret, _v = forward_returns(bars, 5)["600000"]
    assert np.all(np.asarray(bar) == "time")
    assert np.all(np.asarray(lab) == 0)
    for i in range(len(feats)):
        assert float(ret[i]) == pytest.approx(float(sym_ret[i]), abs=1e-12)


def test_suspended_bar_does_not_trigger_and_exit_defers():
    """停牌 bar（volume=0）即使 high/low 越界也不触轨；平仓价顺延到最后一个可交易日。"""
    rows = _BASE_HEAD + [
        # bar2 停牌：high/low 越界但 volume=0，且停牌日不可能成交
        (100.0, 130.0, 70.0, 100.0, 0.0),
        (100.0, 105.0, 96.0, 102.0, 1e6),    # bar3 可交易，未触轨
        # bar4 停牌（窗口末根）→ 平仓价必须回退到 bar3 的 close=102
        (102.0, 140.0, 60.0, 102.0, 0.0),
    ]
    ret, lab, bar, _, _ = _run(rows, h=3, up=0.10, dn=0.08)
    assert bar == "time" and lab == 0
    assert ret == pytest.approx(102.0 / 100.0 - 1.0)


def test_all_suspended_window_is_invalid():
    """窗口内全不可交易（含入场 bar 停牌）→ 无法建仓/平仓 → ret=NaN / barrier="none"。"""
    rows = [(100.0, 100.5, 99.5, 100.0, 1e6),      # bar0 决策日（可交易）
            (100.0, 130.0, 70.0, 100.0, 0.0),      # bar1 入场日停牌 → 无法建仓
            (100.0, 130.0, 70.0, 100.0, 0.0),
            (100.0, 130.0, 70.0, 100.0, 0.0),
            (100.0, 130.0, 70.0, 100.0, 0.0)]
    ret, lab, bar, _, _ = _run(rows, h=3, up=0.10, dn=0.08)
    assert np.isnan(ret) and lab == 0 and bar == "none"


def test_entry_gap_guard_nan():
    """入场日相对前收跳空 >21%（除权/污染）→ 标签置 NaN（与 forward_returns 同守卫）。"""
    rows = [(100.0, 100.5, 99.5, 100.0, 1e6),
            (150.0, 151.0, 149.0, 150.0, 1e6),   # 入场 open 跳空 +50%
            (150.0, 151.0, 149.0, 150.0, 1e6),
            (150.0, 151.0, 149.0, 150.0, 1e6),
            (150.0, 151.0, 149.0, 150.0, 1e6)]
    ret, lab, bar, _, _ = _run(rows, h=3, up=0.10, dn=0.08)
    assert np.isnan(ret) and bar == "none"


def test_vol_scaled_barriers_per_sample():
    """up/dn 支持逐样本数组（波动率自适应屏障）；宽度 NaN 的样本 skip。"""
    rows = _BASE_HEAD + [
        (100.5, 104.0, 99.0, 103.0, 1e6),    # bar2：high 触 3% 上轨（103）
        (103.0, 106.0, 98.0, 105.0, 1e6),
        (105.0, 106.0, 100.0, 101.0, 1e6),
        (101.0, 102.0, 100.0, 101.0, 1e6),   # 供 p=1 的窗口使用
    ]
    dates = pd.bdate_range("2025-01-02", periods=len(rows)).strftime("%Y-%m-%d").tolist()
    bars = _bars(rows, dates)
    # 两个**不同**决策日（p=0 有宽度、p=1 宽度 NaN → 无效）
    feats = _features([dates[0], dates[1]], "600000")
    up = np.array([0.03, np.nan])
    dn = np.array([0.02, np.nan])
    ret, lab, bar = triple_barrier_labels(bars, feats, 3, up, dn)
    assert bar[0] == "up" and lab[0] == 1
    assert ret[0] == pytest.approx(103.0 / 100.0 - 1.0)
    assert np.isnan(ret[1]) and bar[1] == "none"


def test_rejects_bad_arguments():
    rows = _BASE_HEAD + [(100.0, 101.0, 99.0, 100.0, 1e6)] * 3
    dates = pd.bdate_range("2025-01-02", periods=len(rows)).strftime("%Y-%m-%d").tolist()
    bars = _bars(rows, dates)
    feats = _features([dates[0]])
    with pytest.raises(ValueError, match="up"):
        triple_barrier_labels(bars, feats, 3, 0.0, 0.08)      # 标量必须 >0
    with pytest.raises(ValueError, match="dn"):
        triple_barrier_labels(bars, feats, 3, 0.10, -0.08)
    with pytest.raises(ValueError, match="h"):
        triple_barrier_labels(bars, feats, 0, 0.10, 0.08)
    with pytest.raises(ValueError, match="长度"):
        triple_barrier_labels(bars, feats, 3, np.array([0.1, 0.2]), 0.08)
    # 缺 high/low 列 → 明确报错（不静默全 NaN）
    bad = {"600000": bars["600000"].drop(columns=["high", "low"])}
    with pytest.raises(ValueError, match="high"):
        triple_barrier_labels(bad, feats, 3, 0.10, 0.08)


def test_cost_rate_and_alignment_to_features_order():
    """cost_rate 从收益中扣除；返回值逐行对齐 features 的**位置顺序**（含乱序）。"""
    rows = _BASE_HEAD + [
        (100.5, 101.0, 99.0, 100.0, 1e6),
        (100.0, 101.0, 99.0, 100.0, 1e6),
        (100.0, 101.0, 99.0, 100.0, 1e6),
        (100.0, 101.0, 99.0, 100.0, 1e6),
    ]
    dates = pd.bdate_range("2025-01-02", periods=len(rows)).strftime("%Y-%m-%d").tolist()
    bars = _bars(rows, dates)
    # 乱序 + 早期日期（窗口不足 → 无效）混合，验证按位置对齐
    feats = pd.DataFrame({"symbol": ["600000", "600000"],
                          "date": [dates[0], dates[-1]]})
    ret, lab, bar = triple_barrier_labels(bars, feats, 3, 0.99, 0.99, cost_rate=0.003)
    assert ret[0] == pytest.approx(100.0 / 100.0 - 1.0 - 0.003)
    assert np.isnan(ret[1]) and bar[1] == "none"     # 末日无未来窗口
