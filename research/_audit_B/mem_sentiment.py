# -*- coding: utf-8 -*-
"""审计用：P0 内存实测 —— load_sentiment_by_date 全表加载的真实开销（只读库）。"""
from __future__ import annotations

import gc
import os
import sqlite3
import sys
import time

import pandas as pd

sys.path.insert(0, "E:/ai-quant")
DB = "E:/aiq-portable/data/aiq.db"


def rss_mb():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024
    except Exception:
        return float("nan")


class ROStore:
    """只读 store shim：语义与 SqliteStore.query 一致（list[dict]）。"""

    def query(self, sql, params=()):
        con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in con.execute(sql, params).fetchall()]
        finally:
            con.close()


from aiq.features.pipeline import load_sentiment_by_date

base = rss_mb()
print(f"基线 RSS {base:.0f} MB", flush=True)
t0 = time.time()
sent = load_sentiment_by_date(ROStore())
t1 = time.time()
r1 = rss_mb()
print(f"load_sentiment_by_date: {t1-t0:.1f}s  RSS {r1:.0f} MB (+{r1-base:.0f} MB)  "
      f"日期数 {len(sent)}", flush=True)

# 复刻 _add_sentiment 的 sent 构造
recs = []
for d, syms in sent.items():
    for s, feat in syms.items():
        recs.append({"date": d, "symbol": s, **feat})
print(f"recs 条数 {len(recs)}", flush=True)
t0 = time.time()
sent_df = pd.DataFrame(recs)
t1 = time.time()
r2 = rss_mb()
print(f"pd.DataFrame(recs): {t1-t0:.1f}s  shape={sent_df.shape}  "
      f"RSS {r2:.0f} MB (+{r2-r1:.0f} MB)", flush=True)
print(f"  其中 object 列: {[c for c in sent_df.columns if sent_df[c].dtype == object]}",
      flush=True)

# 模拟与 4.4 万行特征帧 merge
feat = pd.DataFrame({"symbol": ["600519"] * 44000,
                     "date": pd.date_range("2026-09-01", periods=44000,
                                           freq="min").strftime("%Y-%m-%d")})
r3 = rss_mb()
t0 = time.time()
feat["_d"] = feat["date"].astype(str)
feat["_s"] = feat["symbol"].astype(str)
m = feat.merge(sent_df, how="left", left_on=["_d", "_s"],
               right_on=["date", "symbol"], suffixes=("", "_s"))
t1 = time.time()
r4 = rss_mb()
print(f"merge: {t1-t0:.1f}s shape={m.shape} RSS {r4:.0f} MB "
      f"(峰值估计 +{max(r4-r3, r4-r2):.0f} MB)", flush=True)
print(f"总净增 {r4-base:.0f} MB", flush=True)
del m, feat, sent_df, recs, sent
gc.collect()
print(f"释放后 RSS {rss_mb():.0f} MB", flush=True)

# sqlite 侧时间占比
t0 = time.time()
n_ff = ROStore().query("SELECT COUNT(*) FROM fund_flow_daily")
t1 = time.time()
print(f"COUNT(fund_flow_daily) 单查询 {t1-t0:.2f}s", flush=True)
