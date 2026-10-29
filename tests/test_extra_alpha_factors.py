"""2026-10-29：新 alpha 后置因子回归（onin_div5 / flow_strength5 / follow_gap5）。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


DATES = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09",
         "2026-01-12", "2026-01-13", "2026-01-14"]


class FakeStore:
    def __init__(self, bars, flow=None, val=None, inst=None, levmain=None, index_rows=None):
        self.bars = bars          # columns: symbol, trade_date, open, close, amount
        self.flow = flow or []
        self.val = val or []
        self.inst = inst or []
        self.levmain = levmain or []
        self.index_rows = index_rows or []

    def query(self, sql, params=()):
        q = " ".join(sql.split())
        if "symbol = '000300'" in q:
            return self.index_rows
        if "FROM margin_daily" in q:
            return self.levmain
        if "FROM fund_flow_daily" in q:
            return self.flow
        if "FROM daily_valuation" in q:
            return self.val
        if "FROM instrument" in q:
            return self.inst
        if "FROM daily_bar" in q:
            cols = ["symbol", "trade_date"]
            for c in ("open", "close", "high", "low", "amount"):
                if c in q:
                    cols.append(c)
            out = []
            for r in list(self.bars) + list(self.index_rows):
                d = {c: r[c] for c in cols if c in r}
                if all(c in d for c in cols):
                    out.append(d)
            return out
        return []


def _bars_constant(open_=10.0, close_=10.1, amount=1000.0):
    rows = []
    for sym in ("600000", "000001"):
        for d in DATES:
            rows.append({"symbol": sym, "trade_date": d, "open": open_,
                         "close": close_, "high": close_ + 0.2, "low": open_ - 0.2,
                         "amount": amount})
    return rows


def _features():
    return pd.DataFrame({"symbol": ["600000", "000001"],
                         "date": [DATES[-1], DATES[-1]]})


def test_onin_div5_value():
    from aiq.features.extra_factors import _add_onin_div5
    out = _add_onin_div5(_features(), FakeStore(_bars_constant()))
    over = np.log(10.0 / 10.1)
    intra = np.log(10.1 / 10.0)
    expect = 5 * over - 5 * intra
    assert np.allclose(out["f_onin_div5"].values, expect, rtol=1e-9)


def test_flow_strength5_value():
    from aiq.features.extra_factors import _add_flow_strength5
    flow = [{"trade_date": d, "symbol": "600000", "sl": 100.0, "amt": 1000.0}
            for d in DATES[-5:]]
    feats = pd.DataFrame({"symbol": ["600000"], "date": [DATES[-1]]})
    out = _add_flow_strength5(feats, FakeStore(_bars_constant(), flow=flow))
    assert np.isclose(out["f_flow_strength5"].iloc[0], -100.0 * 5 / (1000.0 * 5), rtol=1e-9)


def test_follow_gap5_basic():
    from aiq.features.extra_factors import _add_follow_gap5
    syms = ["600001", "600002", "600003", "600004"]
    bars, val = [], []
    for i, sym in enumerate(syms):
        cap = 100.0 * (i + 1)
        for j, d in enumerate(DATES):
            close = 10.0 + 0.1 * i + 0.01 * j * (i + 1)   # 不同斜率 → 不同 5d 收益
            bars.append({"symbol": sym, "trade_date": d, "open": close, "close": close})
            val.append({"symbol": sym, "trade_date": d, "market_cap": cap})
    inst = [{"symbol": s, "industry": "银行"} for s in syms]
    feats = pd.DataFrame({"symbol": syms, "date": [DATES[-1]] * 4})
    out = _add_follow_gap5(feats, FakeStore(bars, val=val, inst=inst))
    assert out["f_follow_gap5"].notna().all()
    # 同组 z 分数均值应为 0
    assert abs(float(out["f_follow_gap5"].mean())) < 1e-9


def test_vol_clv_value():
    from aiq.features.extra_factors import _add_vol_clv
    out = _add_vol_clv(_features(), FakeStore(_bars_constant()))
    # 成交额恒定 → z 分数恒 0 → 因子恒 0（可验证接线）
    assert np.allclose(out["f_vol_clv"].dropna().values, 0.0, atol=1e-9)


def test_dispatcher_gating():
    from aiq.features.extra_factors import SUPPORTED, add_extra_factors
    assert {"onin_div5", "flow_strength5", "follow_gap5", "vol_clv"} <= set(SUPPORTED)
    feats = _features()
    same = add_extra_factors(feats.copy(), {"ml": {}}, FakeStore([]))
    assert "f_onin_div5" not in same.columns
    on = add_extra_factors(_features(), {"ml": {"extra_factors": ["onin_div5"]}},
                           FakeStore(_bars_constant()))
    assert "f_onin_div5" in on.columns


def test_dispatch_covers_all_supported():
    """回归锁（2026-10-29 VOLCLV 空跑事故）：SUPPORTED 里的每个因子都必须在
    add_extra_factors 的 dispatch 链里有分支，否则静默空操作、模型 cols 缺列。"""
    import inspect
    from aiq.features.extra_factors import SUPPORTED, add_extra_factors
    src = inspect.getsource(add_extra_factors)
    for name in SUPPORTED:
        if name.startswith("margin_"):
            assert "margin_bal_ratio" in src and "_add_margin(" in src
            continue
        grouped = f'"{name}"' in src and "for n in (" in src
        assert (f'"{name}" in names' in src) or grouped, f"{name} 缺 dispatch 分支"
        alt = "levmain_div" if name == "lev_main_div" else name
        grouped_call = "_add_looo_link(" in src and name.startswith("looo_")
        assert (f"_add_{name}(" in src) or (f"_add_{alt}(" in src) or grouped_call, f"{name} 缺 _add_ 调用"


def test_lev_main_div_value():
    from aiq.features.extra_factors import _add_levmain_div
    rows = []
    for d in DATES[-6:]:
        rows.append({"date": d, "symbol": "600000", "lev_buy": 100.0, "sl": 10.0, "amt": 1000.0})
        rows.append({"date": d, "symbol": "000001", "lev_buy": 50.0, "sl": 40.0, "amt": 1000.0})
    feats = pd.DataFrame({"symbol": ["600000", "000001"], "date": [DATES[-1], DATES[-1]]})
    out = _add_levmain_div(feats, FakeStore(_bars_constant(), levmain=rows))
    got = dict(zip(out["symbol"], out["f_lev_main_div"]))
    # lev5: A=0.1 B=0.05; inst5: A=0.01 B=0.04
    # factor_A = rank_lev(A)=1.0 - rank_inst(A)=0.5 = +0.5
    # factor_B = 0.5 - 1.0 = -0.5
    assert abs(got["600000"] - 0.5) < 1e-9, got
    assert abs(got["000001"] + 0.5) < 1e-9, got


def test_beta_shift_basic():
    from aiq.features.extra_factors import _add_beta_shift
    rows = [{"symbol": "000300", "trade_date": d, "close": 100.0 + i}
            for i, d in enumerate(DATES)]
    feats = pd.DataFrame({"symbol": ["600000"], "date": [DATES[-1]]})
    out = _add_beta_shift(feats, FakeStore(_bars_constant(), index_rows=rows))
    # 数据太短（<30 行）→ 结果允许 NaN，但列必须存在且不报错
    assert "f_beta_shift" in out.columns


def test_new_factors_registered():
    """回归锁（2026-10-29 21:10 事故）：函数已实现但 SUPPORTED/dispatch 未接线 ->
    训练静默变成"无因子"模型（未知因子仅 warning）。这里显式断言新因子已注册。"""
    import inspect
    from aiq.features.extra_factors import SUPPORTED, add_extra_factors
    for name in ("lev_main_div", "beta_shift"):
        assert name in SUPPORTED, name
        assert f'"{name}" in names' in inspect.getsource(add_extra_factors), name


def test_twin_gap5_basic():
    from aiq.features.extra_factors import _add_twin_gap5
    n_days = 90
    dates = pd.date_range("2026-01-05", periods=n_days, freq="B").strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(0)
    syms4 = ["600001", "600002", "600003", "600004"]
    base = rng.normal(0, 0.01, size=n_days).cumsum()
    bars, inst = [], []
    for k, s in enumerate(syms4):
        path = base + rng.normal(0, 0.005, size=n_days)
        closes = 10 * np.exp(path + k * 0.001)
        for d, c in zip(dates, closes):
            bars.append({"symbol": s, "trade_date": d, "close": float(c)})
        inst.append({"symbol": s, "industry": "测试行业"})
    feats = pd.DataFrame({"symbol": syms4, "date": [dates[-1]] * 4})
    out = _add_twin_gap5(feats, FakeStore(bars, inst=inst))
    assert "f_twin_gap5" in out.columns
    assert out["f_twin_gap5"].notna().sum() >= 1


def test_looo_link_basic():
    from aiq.features.extra_factors import _add_looo_link
    n_days = 90
    dates = pd.date_range("2026-01-05", periods=n_days, freq="B").strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(1)
    syms4 = ["600001", "600002", "600003", "600004"]
    bars, inst = [], []
    base = rng.normal(0, 0.01, size=n_days).cumsum()
    for k, s in enumerate(syms4):
        path = base + rng.normal(0, 0.004, size=n_days)
        closes = 10 * np.exp(path)
        for d, c in zip(dates, closes):
            bars.append({"symbol": s, "trade_date": d, "close": float(c)})
        inst.append({"symbol": s, "industry": "测试行业"})
    feats = pd.DataFrame({"symbol": syms4, "date": [dates[-1]] * 4})
    out = _add_looo_link(feats, FakeStore(bars, inst=inst), ("looo_catchup", "looo_corr"))
    assert "f_looo_catchup" in out.columns and "f_looo_corr" in out.columns
    assert out["f_looo_corr"].notna().sum() >= 1


def test_dispatch_and_supported_are_bidirectional():
    """双向回归锁（2026-10-29 三次空跑事故）：dispatch 里引用的因子名集合
    必须与 SUPPORTED 完全一致（margin_* 与 looo_* 共用分组分支，但名字必须出现）。"""
    import inspect, re
    from aiq.features.extra_factors import SUPPORTED, add_extra_factors
    src = inspect.getsource(add_extra_factors)
    quoted = set(re.findall(r'"([a-z][a-z_0-9]+)"', src))
    expect = set(SUPPORTED)
    assert quoted == expect, (quoted ^ expect)
