# -*- coding: utf-8 -*-
"""task-11 探查五：v1 版本内 sina_raw / baostock_qfq 的来源切换点与跳变幅度。"""
import sqlite3

import numpy as np

con = sqlite3.connect("file:E:/aiq-portable/data/aiq.db?mode=ro", uri=True)

print("== v1 内 source × 日期边界（近 5 个月）==")
for r in con.execute(
        "SELECT data_version, source, COUNT(*) n, MIN(trade_date) a, MAX(trade_date) b "
        "FROM daily_bar WHERE trade_date >= '2026-06-01' "
        "GROUP BY data_version, source ORDER BY data_version, n DESC"):
    print("  ", r)

print("\n== 每日 source 构成（2026-09-25 起） ==")
for r in con.execute(
        "SELECT trade_date, source, COUNT(*) n FROM daily_bar "
        "WHERE trade_date >= '2026-09-25' AND trade_date <= '2026-10-16' "
        "GROUP BY trade_date, source ORDER BY trade_date, source"):
    print("  ", r)

# 样本符号（buy 推荐）在边界前后的跳变
syms = [r[0] for r in con.execute(
    "SELECT DISTINCT symbol FROM recommendation WHERE action='buy' "
    "AND profile IN ('star','main')")]
jumps = []
for s in syms:
    rows = con.execute(
        "SELECT trade_date, source, close FROM daily_bar "
        "WHERE symbol=? AND data_version='v1' AND trade_date >= '2026-09-25' "
        "AND trade_date <= '2026-10-20' ORDER BY trade_date", (s,)).fetchall()
    prev = None
    for d, src, c in rows:
        if prev is not None and src != prev[1]:
            if prev[2] and c:
                jumps.append((s, prev[0], d, prev[1], src, c / prev[2] - 1.0))
        prev = (d, src, c)
print(f"\n== 源切换点跳变（样本 {len(syms)} 只）==")
if jumps:
    arr = np.array([abs(j[5]) for j in jumps])
    print(f"  切换笔数 {len(jumps)}，|跳变| 中位 {np.median(arr):.2%}，"
          f"p90 {np.percentile(arr, 90):.2%}，max {arr.max():.2%}，"
          f">5% 的笔数 {(arr > 0.05).sum()}")
    for j in sorted(jumps, key=lambda x: -abs(x[5]))[:6]:
        print(f"   {j[0]} {j[1]}({j[3]}) → {j[2]}({j[4]}): {j[5]:+.2%}")
else:
    print("  无源切换（样本窗口内来源一致）")
con.close()
