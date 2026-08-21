"""M4 行业动量特征（2026-08-21）：f_ind_mom_10/20/60。

覆盖：①数值正确性（手算行业均值）②防泄漏（截断 T 后数据 ≤T 值逐位不变）
③列恒生成契约（无数据全 NaN，训练/实盘列集不漂移）④bulk 集成接线。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aiq.features.pipeline import (_add_industry_momentum,
                                   build_industry_momentum,
                                   compute_features_bulk)

IND = {"A1": "X", "A2": "X", "B1": "Y"}
_COLS = ("f_ind_mom_10", "f_ind_mom_20", "f_ind_mom_60")


def _bars(sym, closes, dates):
    p = np.asarray(closes, dtype=float)
    return pd.DataFrame({
        "symbol": sym, "trade_date": dates,
        "open": p * 0.999, "high": p * 1.01, "low": p * 0.99,
        "close": p, "volume": np.full(len(p), 1e6), "amount": None,
        "limit_up": p * 1.1, "limit_down": p * 0.9, "suspended": 0,
    })


def _mini_bars():
    dates = pd.bdate_range("2026-06-01", periods=25).strftime("%Y-%m-%d")
    bars = {
        "A1": _bars("A1", [100.0] * 25, dates),
        # A2：d10 收盘从 100→200，恰跨 10 交易日 → mom10(d10)=1.0
        "A2": _bars("A2", [100.0] * 10 + [200.0] * 15, dates),
        "B1": _bars("B1", [50.0] * 25, dates),
    }
    return dates, bars


def test_build_momentum_values():
    dates, bars = _mini_bars()
    mom = build_industry_momentum(bars, IND)
    d10 = dates[10]
    # X 行业 = mean(A1=0.0, A2=1.0) = 0.5；Y 行业 = B1 恒定 → 0.0
    assert abs(mom[d10]["X"]["f_ind_mom_10"] - 0.5) < 1e-9
    assert abs(mom[d10]["Y"]["f_ind_mom_10"] - 0.0) < 1e-9
    # 窗口不足处无键（NaN 由合并层兜底）
    assert all("f_ind_mom_10" not in v for v in mom[dates[5]].values())


def test_build_momentum_no_lookahead():
    """防泄漏：截断 T 之后的日线，≤T 的动量值必须逐位不变。"""
    dates, bars = _mini_bars()
    mom_full = build_industry_momentum(bars, IND)
    cut = dates[18]
    bars_trunc = {s: b[b["trade_date"] <= cut].reset_index(drop=True)
                  for s, b in bars.items()}
    mom_trunc = build_industry_momentum(bars_trunc, IND)
    for d in dates[:19]:
        assert mom_trunc[d] == mom_full[d], f"{d} 截断前后不一致（未来函数！）"


def test_timestamp_dates_keys_normalized_and_values_land():
    """回归（2026-08-22 首次沙箱训练实证）：调用方把 trade_date 转成 datetime64
    后（train.py load 阶段统一 to_datetime），字典键曾带 " 00:00:00" 尾巴 →
    与缓存纯日期键全量失配 → 特征全 NaN 被剔除（增益 0.0%）。本测试锁死：
    双侧 Timestamp 场景下键归一 + 值正确落位。"""
    dates_ts = pd.bdate_range("2026-06-01", periods=25)   # 真 Timestamp，非字符串
    bars = {
        "A1": _bars("A1", [100.0] * 25, dates_ts),
        "A2": _bars("A2", [100.0] * 10 + [200.0] * 15, dates_ts),
        "B1": _bars("B1", [50.0] * 25, dates_ts),
    }
    mom = build_industry_momentum(bars, IND)
    filled = {d: v for d, v in mom.items() if v}
    assert filled
    kd = next(iter(filled))
    assert " " not in kd and len(kd) == 10, f"字典键含时间尾: {kd!r}"

    # 端到端：df["date"] 同样是 Timestamp → 值必须落位（修复前全 NaN）
    d10 = pd.Timestamp(dates_ts[10])
    df = pd.DataFrame({"symbol": ["A1"], "date": [d10]})
    out = _add_industry_momentum(df, IND, mom)
    assert abs(out.loc[0, "f_ind_mom_10"] - 0.5) < 1e-9


def test_add_industry_momentum_contract_no_data():
    """列恒生成契约：无字典/无映射 → 三列存在且全 NaN。"""
    df = pd.DataFrame({"symbol": ["A1", "B1"], "date": ["2026-06-01"] * 2})
    for im, md in ((None, None), (IND, None), (None, {"2026-06-01": {"X": {
            "f_ind_mom_10": 0.1}}}) ):
        out = _add_industry_momentum(df.copy(), im, md)
        for c in _COLS:
            assert c in out.columns
            assert out[c].isna().all()


def test_add_industry_momentum_fill_and_unmatched_nan():
    dates, bars = _mini_bars()
    mom = build_industry_momentum(bars, IND)
    df = pd.DataFrame({"symbol": ["A1", "B1", "ZZZ"],
                       "date": [dates[10], dates[10], dates[10]]})
    out = _add_industry_momentum(df, IND, mom)
    assert abs(out.loc[0, "f_ind_mom_10"] - 0.5) < 1e-9   # A1 ∈ X
    assert abs(out.loc[1, "f_ind_mom_10"] - 0.0) < 1e-9   # B1 ∈ Y
    assert np.isnan(out.loc[2, "f_ind_mom_10"])           # 未映射股 → NaN


def test_bulk_wires_industry_momentum(synth_bars):
    """bulk 集成：传入字典后行值与字典查找一致（训练路径同款调用）。"""
    imap = {"688981": "半导体", "688001": "半导体", "600519": "白酒"}
    mom = build_industry_momentum(synth_bars, imap)
    assert mom, "synth 数据应可构建出动量字典"
    df = compute_features_bulk(synth_bars, {}, "t",
                               industry_map=imap,
                               industry_momentum_by_date=mom)
    assert not df.empty
    for c in _COLS:
        assert c in df.columns
    assert df[c].notna().any()
    # 抽一行核对：值 == 字典里该 (date, industry) 的值
    r = df[df["f_ind_mom_20"].notna()].iloc[0]
    d, ind = str(r["date"]), imap[r["symbol"]]
    assert abs(r["f_ind_mom_20"] - mom[d][ind]["f_ind_mom_20"]) < 1e-9


def test_bulk_without_dict_all_nan(synth_bars):
    """bulk 不传字典 → 列存在全 NaN（旧调用方零破坏）。"""
    imap = {"688981": "半导体", "688001": "半导体", "600519": "白酒"}
    df = compute_features_bulk(synth_bars, {}, "t", industry_map=imap)
    for c in _COLS:
        assert c in df.columns and df[c].isna().all()
