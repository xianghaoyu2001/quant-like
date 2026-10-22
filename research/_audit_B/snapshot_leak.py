# -*- coding: utf-8 -*-
"""审计用：快照列跨日污染（潜在未来函数）+ pb 长表加载开销。"""
from __future__ import annotations

import os
import sqlite3
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "E:/ai-quant")
from aiq.features.pipeline import (_add_snapshot_features,
                                   _neutralize_snapshot_features)

log = print
log("=" * 72)
log("F. _add_snapshot_features 只按 symbol 映射，不分日期 → 历史行拿到当日快照")
log("=" * 72)
df = pd.DataFrame({
    "symbol": ["600000", "600000", "600000", "600001", "600001", "600001"],
    "date": ["2026-09-25", "2026-09-28", "2026-09-29"] * 2})
snap = pd.DataFrame({"symbol": ["600000", "600001"],
                     "change_pct": [7.7, -3.3],
                     "turnover_rate": [9.9, 1.1]})
out = _add_snapshot_features(df.copy(), snap)
log(out.to_string(index=False))
log("  → 2026-09-25/28 两天的行也拿到了 09-29 盘中的 change_pct（跨日赋值）")
out2 = _neutralize_snapshot_features(out.copy())
log("  中性化后（按 date 分组减均值）:")
log(out2.to_string(index=False))

log("")
log("=" * 72)
log("G. _build_ind_state 的 pb 长表（无日期过滤）加载开销")
log("=" * 72)
DB = "E:/aiq-portable/data/aiq.db"
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
con.row_factory = sqlite3.Row
t0 = time.time()
rows = [dict(r) for r in con.execute(
    "SELECT trade_date, symbol, pb_mrq FROM daily_valuation "
    "WHERE pb_mrq IS NOT NULL").fetchall()]
t1 = time.time()


def rss():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024
    except Exception:
        return float("nan")


log(f"  行数 {len(rows)}  查询+转 dict {t1-t0:.1f}s  RSS {rss():.0f} MB")
t0 = time.time()
pv = pd.DataFrame(rows)
log(f"  pd.DataFrame {time.time()-t0:.1f}s shape={pv.shape} RSS {rss():.0f} MB")
pb = pv.pivot(index="trade_date", columns="symbol", values="pb_mrq").sort_index()
log(f"  pivot shape={pb.shape} RSS {rss():.0f} MB  "
    f"（rolling(250).apply 对 {pb.shape[1]} 个行业序列）")
con.close()
