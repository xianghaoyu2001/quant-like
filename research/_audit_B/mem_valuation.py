# -*- coding: utf-8 -*-
"""审计用：估值加载内存 + ffill 窗口截断复现（只读）。"""
from __future__ import annotations

import gc
import os
import sqlite3
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "E:/ai-quant")


def rss_mb():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024
    except Exception:
        return float("nan")


log = print
from aiq.features.pipeline import _add_valuation

log("=" * 72)
log("C'. _add_valuation ffill 被窗口截断（观测间隔 > 窗口长度）")
log("=" * 72)
d40 = pd.bdate_range("2026-01-01", periods=40).strftime("%Y-%m-%d")
feat = pd.DataFrame({"symbol": "600000", "date": d40})
# 只在第 0、15 日有估值（模拟百度半月频），最后 24 天无观测
val_map = {"600000": pd.DataFrame(
    [{"symbol": "600000", "trade_date": d40[i], "pe_ttm": 20.0 + i, "pb_mrq": 2.0,
      "ps_ttm": np.nan, "turnover_rate": 1.0, "market_cap": 1e10} for i in (0, 15)])}
full = _add_valuation(feat.copy(), val_map)
log("  训练口径（全历史帧）尾部 10 天 f_pe_ttm:",
    [None if pd.isna(x) else round(x, 1) for x in full["f_pe_ttm"].tail(10)])
cut = feat[feat["date"] >= d40[-10]]
live = _add_valuation(cut.copy(), val_map)
log("  实盘口径（min_date=asof-10天）尾部 10 天 f_pe_ttm:",
    [None if pd.isna(x) else round(x, 1) for x in live["f_pe_ttm"].tail(10)])
log("  → 同一批 (symbol,date) 训练有值、实盘 NaN 的行数:",
    int(full["f_pe_ttm"].tail(10).notna().sum() - live["f_pe_ttm"].tail(10).notna().sum()),
    "/ 10")

log("")
log("=" * 72)
log("D'. load_valuation_many(全 universe) 的真实内存/耗时")
log("=" * 72)
DB = "E:/aiq-portable/data/aiq.db"


class ROStore:
    def query(self, sql, params=()):
        con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in con.execute(sql, params).fetchall()]
        finally:
            con.close()


st = ROStore()
base = rss_mb()
syms = [r["symbol"] for r in st.query(
    "SELECT symbol FROM instrument WHERE status='active'")]
log(f"  universe 股票数 {len(syms)}  基线 RSS {base:.0f} MB")
t0 = time.time()
placeholders = ",".join("?" * len(syms))
rows = st.query(f"SELECT * FROM daily_valuation WHERE symbol IN ({placeholders}) "
                f"AND data_version='v1'", syms)
t1 = time.time()
out = {}
for r in rows:
    out.setdefault(r["symbol"], []).append(r)
r1 = rss_mb()
log(f"  load_valuation_many(dict): {t1-t0:.1f}s 行数 {len(rows)}  "
    f"RSS {r1:.0f} MB (+{r1-base:.0f} MB)")
t0 = time.time()
parts = [pd.DataFrame(v) for v in out.values() if v]
val = pd.concat(parts, ignore_index=True)
t1 = time.time()
r2 = rss_mb()
log(f"  pd.DataFrame per symbol + concat: {t1-t0:.1f}s shape={val.shape}  "
    f"RSS {r2:.0f} MB (+{r2-r1:.0f} MB)")
log(f"  仅保留实际用到的 5 列后: ", end="")
keep = ["symbol", "trade_date", "pe_ttm", "pb_mrq", "ps_ttm", "turnover_rate",
        "market_cap"]
val2 = val[[c for c in keep if c in val.columns]]
gc.collect()
log(f"shape={val2.shape} RSS {rss_mb():.0f} MB")
log(f"  峰值合计 {rss_mb()-base:.0f} MB（每 30 分钟一个周期，一次性的）")
log("  注：本表实际只有 asof-10 天 的约 4.4 万行会被用到")
