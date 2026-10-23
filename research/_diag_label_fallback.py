# -*- coding: utf-8 -*-
"""验证假设：label_min_group 设太大 → 大量样本回退全市场中位数 → 行业中性化被架空。

对每个轨、每个 min_group 取值，统计"回退比例"（组内样本数 < min_group 的行占比）。
回退比例越高，标签就越接近旧实现（按 date 全市场中位数）。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config
from aiq.data.industry import load_industry_map
from aiq.data.sqlite_store import SqliteStore

cfg = load_config()
store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
ind_map = load_industry_map(store)
print(f"行业映射覆盖 {len(ind_map)} 只")

# 取最近 ~250 个交易日的 symbol 清单（用缓存里的 date/symbol 就够）
from aiq.features.pipeline import feature_cache_path
import glob
cache = Path(feature_cache_path(cfg["paths"]["data_dir"], "v1"))
if not cache.exists():
    c = sorted(glob.glob(str(Path(cfg["paths"]["data_dir"]) / "cache" / "features_*.pkl")))
    cache = Path(max(c, key=lambda x: Path(x).stat().st_mtime))
f = pd.read_pickle(cache)
f["date"] = f["date"].astype(str)
f["symbol"] = f["symbol"].astype(str).str.zfill(6)
dates = sorted(f["date"].unique())[-250:]
f = f[f["date"].isin(dates)][["date", "symbol"]].copy()
f["industry"] = f["symbol"].map(ind_map).fillna("未知")
print(f"样本 {len(f):,} 行 / {len(dates)} 个交易日\n")

TRACKS = {
    "star": ("688", "689"),
    "main": ("600", "601", "603", "605", "000", "001", "002", "003",
             "300", "301", "302"),
}

for name, boards in TRACKS.items():
    sub = f[f["symbol"].str[:3].isin(boards)]
    grp = sub.groupby(["date", "industry"]).size().rename("n").reset_index()
    print(f"== {name}：{len(sub):,} 行，"
          f"{sub['industry'].nunique()} 个行业，"
          f"行业×日 组数 {len(grp):,}")
    print(f"   组规模分位：p10={grp['n'].quantile(.10):.0f} "
          f"p25={grp['n'].quantile(.25):.0f} 中位={grp['n'].median():.0f} "
          f"p75={grp['n'].quantile(.75):.0f} max={grp['n'].max()}")
    # 每个组规模占比 → 加权得到"行级"分布
    rowshare = grp.assign(w=grp["n"]).groupby("n")["w"].sum()
    rowshare = rowshare / rowshare.sum()
    for mg in (3, 5, 10):
        fallback = float(rowshare[rowshare.index < mg].sum())
        print(f"   min_group={mg:2d} → 回退全市场中位数的**行占比 {fallback:5.1%}**"
              f"{'   ← 几乎等于没修' if fallback > 0.5 else ''}")
    print()
