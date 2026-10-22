"""D 项 parity 回归（2026-08-16）：仓位语义单一实现（实盘/回放/回测引擎同源）。

三处锁定：
1. effective_sizing：regime 覆盖 + 熊市宽度减半 + regime max_positions。
2. 引擎 dict 信号路径：每只扁平 position_frac（候选稀疏日总敞口=候选数×pf，
   不再 pf×N 投满）、单只 max_frac 上限、当日 max_positions 档生效。
3. （2026-10-22 审计 D）effective_sizing 的新增 overrides 参数：分轨/分板参数
   注入，旧调用行为逐字不变。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aiq.signals.sizing import effective_sizing

CFG = {
    "signals": {"position_frac": 0.05, "max_frac": 0.15,
                "bear_width_halving": True,
                "regime": {"bull": {"position_frac": 0.08, "max_positions": 10},
                           "bear": {"position_frac": 0.03, "max_positions": 6}}},
    "risk_rules": {"max_positions": 8},
}


def test_effective_sizing_regimes():
    assert effective_sizing(CFG, "neutral", None) == {
        "position_frac": 0.05, "max_positions": 8, "max_frac": 0.15}
    b = effective_sizing(CFG, "bull", None)
    assert b["position_frac"] == 0.08 and b["max_positions"] == 10


def test_effective_sizing_bear_width_halving():
    # 熊市宽度 30% <40% → 减半；宽度 45% 不减；牛市永不减
    assert effective_sizing(CFG, "bear", 0.30)["position_frac"] == 0.015
    assert effective_sizing(CFG, "bear", 0.45)["position_frac"] == 0.03
    assert effective_sizing(CFG, "bull", 0.10)["position_frac"] == 0.08
    # 熊市无宽度数据（快照缺失）→ 不减半（与实盘一致：breadth None 不触发）
    assert effective_sizing(CFG, "bear", None)["position_frac"] == 0.03


def test_effective_sizing_overrides():
    """overrides（分轨/分板参数注入）：优先于 regime 表，仍受熊市宽度减半约束。"""
    # 旧调用（不传 / 传 None）行为逐字不变——向后兼容
    base = {"position_frac": 0.05, "max_positions": 8, "max_frac": 0.15}
    assert effective_sizing(CFG, "neutral", None) == base
    assert effective_sizing(CFG, "neutral", None, overrides=None) == base
    # 三个仓位键可注入
    assert effective_sizing(CFG, "neutral", None,
                            overrides={"position_frac": 0.0625,
                                       "max_positions": 6, "max_frac": 0.12}) == {
        "position_frac": 0.0625, "max_positions": 6, "max_frac": 0.12}
    # 未知键与 None 值忽略（不污染既有语义）
    assert effective_sizing(CFG, "neutral", None,
                            overrides={"position_frac": None, "foo": 1}) == base
    # 熊市宽度减半对"注入后"的 position_frac 依然生效（风控不被绕过）
    ob = effective_sizing(CFG, "bear", 0.30, overrides={"position_frac": 0.04})
    assert ob["position_frac"] == pytest.approx(0.02)


def _mk_bars(syms, dates):
    """构造上涨行情 bars（无停牌/涨跌停约束）。"""
    out = {}
    for s in syms:
        px = pd.Series(10.0, index=dates)
        out[s] = pd.DataFrame({"trade_date": dates, "open": px, "high": px,
                               "low": px, "close": px, "volume": 1e6,
                               "limit_up": px * 2, "limit_down": px * 0.1,
                               "suspended": 0})
    return out


def _run_engine(signals, dates, syms, max_positions=8):
    from aiq.backtest.engine import run_backtest
    bars = _mk_bars(syms, dates)
    bench = pd.DataFrame({"trade_date": dates, "close": [4000.0] * len(dates)})
    return run_backtest({"backtest": {"initial_capital": 1_000_000,
                                      "commission_rate": 0.0, "min_commission": 0.0,
                                      "stamp_tax_rate": 0.0, "transfer_fee_rate": 0.0,
                                      "slippage": 0.0,
                                      "risk_rules": {"enabled": False,
                                                     "max_positions": max_positions}}},
                        signals, bars, benchmark=bench, top_k=5,
                        trade_dates=dates, max_position=0.3)


def test_engine_sparse_candidates_scale_by_count():
    """候选稀疏日：2 只候选 × pf 5% → 总敞口 ~10%（旧实现 pf×8=40% 虚增）。"""
    dates = [f"2026-01-{d:02d}" for d in range(5, 12)]
    syms = ["600001", "600002"]
    sig = {"2026-01-05": {"recs": [("600001", 0.9), ("600002", 0.8)],
                          "position_frac": 0.05, "max_positions": 8,
                          "max_frac": 0.15}}
    res = _run_engine(sig, dates, syms)
    snap = res.positions_by_date[0]
    total_mv = sum(snap.values())
    # 每只 5% × 2 = ~10% 市值（费率为 0，首次买入即目标）
    assert total_mv < 130_000, f"稀疏日敞口应 ~10 万，实际 {total_mv:,.0f}"


def test_engine_max_positions_regime_cap():
    """当日 regime 档 max_positions=6：6 只已持时新候选不再买。"""
    dates = [f"2026-01-{d:02d}" for d in range(5, 15)]
    syms = [f"6000{i:02d}" for i in range(10)]
    d1 = {"recs": [(s, 0.9 - i * 0.01) for i, s in enumerate(syms[:6])],
          "position_frac": 0.05, "max_positions": 6, "max_frac": 0.15}
    # 第二日加入 4 只新候选——regime 档 6 已满 → 不买
    d2 = {"recs": [(s, 0.95 - i * 0.01) for i, s in enumerate(syms[6:])],
          "position_frac": 0.05, "max_positions": 6, "max_frac": 0.15}
    sig = {"2026-01-05": d1, "2026-01-06": d2}
    res = _run_engine(sig, dates, syms)
    n_pos = len([q for q in res.positions_by_date[-1].values() if q > 0])
    assert n_pos <= 6, f"regime 档 6 只上限被突破：{n_pos}"


def test_engine_zero_position_frac_empty():
    """position_frac=0（空仓门）→ 无持仓。"""
    dates = [f"2026-01-{d:02d}" for d in range(5, 10)]
    syms = ["600001"]
    sig = {"2026-01-05": {"recs": [("600001", 0.9)], "position_frac": 0.0,
                          "max_positions": 8, "max_frac": 0.15}}
    res = _run_engine(sig, dates, syms)
    assert all(not [q for q in snap.values() if q > 0]
               for snap in res.positions_by_date)
