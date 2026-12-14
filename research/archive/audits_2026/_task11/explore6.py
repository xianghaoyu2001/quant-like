# -*- coding: utf-8 -*-
"""task-11 探查六：v1 内 source 两两切换的跳变（判断哪些源可视为"同一复权基"）。"""
import sqlite3
from collections import defaultdict

import numpy as np

con = sqlite3.connect("file:E:/aiq-portable/data/aiq.db?mode=ro", uri=True)

syms = [r[0] for r in con.execute(
    "SELECT DISTINCT symbol FROM recommendation WHERE action='buy' "
    "AND profile IN ('star','main')")]
print("样本标的数:", len(syms))

by_pair = defaultdict(list)
src_rows = defaultdict(int)
for s in syms:
    rows = con.execute(
        "SELECT trade_date, source, close FROM daily_bar "
        "WHERE symbol=? AND data_version='v1' AND trade_date >= '2026-06-01' "
        "ORDER BY trade_date", (s,)).fetchall()
    prev = None
    for d, src, c in rows:
        src_rows[src] += 1
        if prev is not None and src != prev[1] and prev[2] and c:
            by_pair[(prev[1], src)].append(c / prev[2] - 1.0)
        prev = (d, src, c)

print("样本内 v1 行来源分布:", dict(src_rows))
print("\n切换对 |跳变| 统计:")
for k, v in sorted(by_pair.items(), key=lambda kv: -len(kv[1])):
    arr = np.abs(np.array(v))
    print(f"  {k[0]:>13} → {k[1]:<13} n={len(v):>4} 中位 {np.median(arr):.2%} "
          f"p90 {np.percentile(arr, 90):.2%} max {arr.max():.2%}  >3%: {(arr > 0.03).sum()}")

# 每只标的的来源集合
multi = defaultdict(set)
for s in syms:
    for r in con.execute(
            "SELECT DISTINCT source FROM daily_bar WHERE symbol=? AND data_version='v1' "
            "AND trade_date >= '2026-06-01'", (s,)):
        multi[s].add(r[0])
print("\n来源组合分布:", {tuple(sorted(v)): sum(1 for x in multi.values() if x == v)
                        for v in {frozenset(v) for v in multi.values()}})
con.close()
