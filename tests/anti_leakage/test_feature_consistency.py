"""特征一致性：逐点计算（回测/实盘）与批量离线计算必须一致。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aiq.data.point_in_time import PointInTimeView
from aiq.features.pipeline import compute_features, compute_features_bulk
from tests.conftest import seed_store


def test_single_point_equals_bulk_row(store, synth_bars):
    seed_store(store, synth_bars)
    dv = "v1"

    # 批量：用合成日线（trade_date 转 datetime）
    bars_by_symbol = {s: df.copy() for s, df in synth_bars.items()}
    for df in bars_by_symbol.values():
        df["trade_date"] = pd.to_datetime(df["trade_date"])
    bulk = compute_features_bulk(bars_by_symbol, {}, "test")
    assert not bulk.empty

    # 抽样若干 (symbol, date) 与逐点计算比对
    # 排除横截面特征（f_cs_*）：单只股票无法构成截面，逐点单股时必然 NaN，
    # 与批量模式的真实分位不可比——横截面一致性由 test_cross_sectional 保证。
    samples = bulk.sample(20, random_state=1)
    for _, row in samples.iterrows():
        symbol, date = row["symbol"], row["date"]
        up_to = pd.Timestamp(date) + pd.Timedelta(hours=15, minutes=30)
        view = PointInTimeView(store, up_to, dv)
        single = compute_features(up_to, view, [symbol], "test")
        if single.empty:
            continue
        srow = single.iloc[0]
        # 中性化列豁免：f_change_pct_today/f_turnover_today 为横截面中性化（减当日
        # 全市场均值）——单股逐点场景截面不完整，均值=自身，值为 0，与全量不可比；
        # as-of 纪律不受影响（中性化只用当日<=T 数据）。截面一致性由 bulk 内部保证。
        feats = [c for c in bulk.columns
                 if c.startswith("f_") and not c.startswith("f_cs_")
                 and c not in ("f_change_pct_today", "f_turnover_today")]
        for c in feats:
            a, b = row.get(c), srow.get(c)
            if pd.isna(a) and pd.isna(b):
                continue
            assert np.isclose(float(a), float(b), equal_nan=True), \
                f"{symbol}@{date} 特征 {c} 不一致: bulk={a} single={b}"


def test_bulk_uses_only_past_data():
    """批量特征的每行只依赖 <= 该日期数据：截断后重算应完全一致。"""
    from tests.conftest import make_feature_frame
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2024-01-02", periods=160)
    price = 100 * np.cumprod(1 + rng.normal(0, 0.02, len(dates)))
    bars = pd.DataFrame({
        "trade_date": [d.strftime("%Y-%m-%d") for d in dates],
        "open": price * 0.999, "high": price * 1.01, "low": price * 0.99, "close": price,
        "volume": rng.uniform(1e6, 5e6, len(dates)), "amount": None,
        "limit_up": price * 1.1, "limit_down": price * 0.9, "suspended": 0,
    })
    full = {"688981": bars.copy()}
    full["688981"]["trade_date"] = pd.to_datetime(full["688981"]["trade_date"])
    bulk_full = compute_features_bulk(full, {}, "t")

    # 截断到某日期后重算
    cut = pd.Timestamp("2024-06-15")
    bars_cut = full["688981"][full["688981"]["trade_date"] <= cut].copy()
    bulk_cut = compute_features_bulk({"688981": bars_cut}, {}, "t")
    assert not bulk_cut.empty

    # 中性化列豁免（原因见 test_single_point_equals_bulk_row 注释）
    feats = [c for c in bulk_full.columns
             if c.startswith("f_")
             and c not in ("f_change_pct_today", "f_turnover_today")]
    for _, r in bulk_cut.iterrows():
        date = r["date"]
        full_row = bulk_full[(bulk_full["symbol"] == "688981") & (bulk_full["date"] == date)]
        assert not full_row.empty
        fr = full_row.iloc[0]
        for c in feats:
            a, b = r.get(c), fr.get(c)
            if pd.isna(a) and pd.isna(b):
                continue
            assert np.isclose(float(a), float(b), equal_nan=True), f"{date} {c}: cut={a} full={b}"
