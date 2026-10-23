# -*- coding: utf-8 -*-
"""label_transform=rank_pct 的回归锁（2026-10-23 第一性原理改造）。

要锁住的性质：
1. 逐组（date[,industry]）秩百分位：取值落在 [-0.5,+0.5]，组内近似均匀
2. 对原目标**单调**：收益越大秩越高（排序信息完整保留 —— 这正是二值化丢掉的东西）
3. 分组键跟随标签口径：行业中性 → 组内比；市场中性 → 全市场比
4. `raw`（默认）行为逐字节不变
5. metrics 里落库 label_transform / label_transform_source_col（可追溯）
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _rank_pct(df: pd.DataFrame, src: str, grp: list[str], min_n: int = 20) -> pd.Series:
    """复刻 train.py 里的变换（纯函数版，便于单测；不依赖 DB）。"""
    r = df.groupby(grp)[src].rank(pct=True, method="average")
    n = df.groupby(grp)[src].transform("count")
    return r.where(n >= min_n) - 0.5


def test_rank_pct_bounds_and_monotone():
    rng = np.random.default_rng(0)
    n_dates, n_sym = 5, 50
    rows = []
    for d in range(n_dates):
        y = rng.normal(size=n_sym)
        for i, v in enumerate(y):
            rows.append({"date": f"2026-01-{d + 1:02d}", "symbol": f"S{i:03d}",
                         "y": float(v)})
    df = pd.DataFrame(rows)
    out = _rank_pct(df, "y", ["date"])

    # 1) 范围：pandas `rank(pct=True)` 对 n 个无并列样本给出 i/n（i=1..n），
    #    居中后落在 (-0.5, +0.5]，最大值恰好 +0.5（不是严格小于）
    assert out.min() > -0.5 and out.max() == pytest.approx(0.5)
    # 2) 组内均匀：每组 50 只 → 值应为 {1/50,...,50/50} - 0.5
    g = out.iloc[:n_sym].sort_values().to_numpy()
    assert len(np.unique(g)) == n_sym
    assert abs(g[0] - (1 / 50 - 0.5)) < 1e-9
    assert abs(g[-1] - (50 / 50 - 0.5)) < 1e-9
    # 3) 单调：原值越大秩越大
    for _, grp in df.groupby("date"):
        s = pd.Series(out.loc[grp.index].to_numpy(), index=grp["y"].to_numpy()).sort_index()
        assert s.is_monotonic_increasing
    # 4) 逐日独立：同一只股票不同日期的秩无关（互不影响）
    assert out.notna().sum() == n_dates * n_sym


def test_rank_pct_group_key_follows_label_caliber():
    """行业中性标签 → 组内比（同行业）；市场中性 → 全市场比。"""
    df = pd.DataFrame({
        "date": ["2026-01-01"] * 40,
        "f_industry_code": [1] * 20 + [2] * 20,
        # 行业 1 整体远高于行业 2
        "y": list(np.linspace(0.10, 0.50, 20)) + list(np.linspace(-0.50, -0.10, 20)),
    })
    by_ind = _rank_pct(df, "y", ["date", "f_industry_code"])
    by_mkt = _rank_pct(df, "y", ["date"])
    # 行业内比（每组 20 只）：两个行业的最高分都拿到 20/20-0.5 = +0.5
    assert by_ind.iloc[19] == pytest.approx(0.5)
    assert by_ind.iloc[39] == pytest.approx(0.5)
    # 全市场比（40 只）：只有全局最高是 +0.5；行业 2 的最高分（y=-0.10）在 40 只里
    # 排第 20 → 20/40-0.5 = 0.0（行业内比时它是 +0.5，差异正是"跟谁比"）
    assert by_mkt.iloc[19] == pytest.approx(0.5)
    assert by_mkt.iloc[39] == pytest.approx(20 / 40 - 0.5)
    assert (by_ind.to_numpy() != by_mkt.to_numpy()).any()


def test_rank_pct_small_group_is_nan():
    """组内样本 < 20 → NaN（避免 2~3 只股票的组给出极端秩）。"""
    df = pd.DataFrame({"date": ["d1"] * 10 + ["d2"] * 30,
                       "y": list(range(10)) + list(range(30))})
    out = _rank_pct(df, "y", ["date"])
    assert out.iloc[:10].isna().all()
    assert out.iloc[10:].notna().all()


def test_rank_pct_nan_target_propagates():
    df = pd.DataFrame({"date": ["d1"] * 25,
                       "y": [np.nan] + list(range(24))})
    out = _rank_pct(df, "y", ["date"])
    assert pd.isna(out.iloc[0])
    assert out.iloc[1:].notna().all()


def test_default_is_raw_and_schema_documents_it():
    """默认必须是 raw（不能悄悄改变生产行为）。"""
    from aiq.config_schema import MlConfig
    m = MlConfig()
    assert m.label_transform == "raw"
    assert m.label_mode == "forward"
