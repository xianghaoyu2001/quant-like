# -*- coding: utf-8 -*-
"""核对市场状态特征是否真的重复（f_mkt_* 五列两两相关 1.0 的真相）。"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PANEL = Path(r"E:\aiq-portable\data\cache"
             r"\eval_panel_main_100d_h20_lb500_v1_2026-04-24_2026-09-16.pkl")
d = joblib.load(PANEL)
df = d["frame"] if isinstance(d, dict) else d
MK = ["f_mkt_ret20", "f_mkt_vol20", "f_mkt_breadth", "f_mkt_dispersion", "f_mkt_regime"]
MK = [c for c in MK if c in df.columns]
print(f"市场特征: {MK}")

# 逐日唯一值（市场特征应当每天一个值）
g = df.groupby("date")[MK].nunique(dropna=False)
print("\n== 每列『每日唯一值个数』的分布（应为 1）")
print(g.max().to_string())

print("\n== 取一天看实际取值")
one = df[df["date"] == sorted(df["date"].unique())[60]][MK].head(5)
print(one.to_string(index=False))

print("\n== 逐日均值序列（前 10 天）")
per_day = df.groupby("date")[MK].mean()
print(per_day.head(10).to_string())

print("\n== 列间是否完全相同（按日聚合后）")
base = per_day[MK[0]]
for c in MK[1:]:
    same = np.allclose(base.to_numpy(dtype=float), per_day[c].to_numpy(dtype=float),
                       equal_nan=True)
    print(f"  {MK[0]} == {c} ? {same}")

print("\n== 其它疑似重复（按日聚合后完全相同）")
allcols = [c for c in df.columns if c.startswith("f_")]
pd_mean = df.groupby("date")[allcols].mean()
dup = []
for i, a in enumerate(allcols):
    for b in allcols[i + 1:]:
        if np.allclose(pd_mean[a].to_numpy(dtype=float), pd_mean[b].to_numpy(dtype=float),
                       equal_nan=True):
            dup.append((a, b))
print(f"  逐日序列完全相同的列对: {len(dup)}")
for a, b in dup[:15]:
    print(f"    {a}  ==  {b}")
