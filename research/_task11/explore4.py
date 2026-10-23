# -*- coding: utf-8 -*-
"""task-11 探查四：daily_bar 的 data_version 分布（决定取哪一版做人收益序列）。"""
import sqlite3

con = sqlite3.connect("file:E:/aiq-portable/data/aiq.db?mode=ro", uri=True)
print("data_version 全体分布（近 3 个月）:")
for r in con.execute(
        "SELECT data_version, COUNT(*) n, MIN(trade_date) a, MAX(trade_date) b "
        "FROM daily_bar WHERE trade_date >= '2026-07-01' "
        "GROUP BY data_version ORDER BY n DESC"):
    print("  ", r)

print("\n有重复的标的样本（近 3 个月）:")
for r in con.execute(
        "SELECT symbol, COUNT(DISTINCT trade_date) nd, COUNT(*) n "
        "FROM daily_bar WHERE trade_date >= '2026-07-01' "
        "GROUP BY symbol HAVING COUNT(*) > COUNT(DISTINCT trade_date) LIMIT 5"):
    print("  ", r)

print("\n某重复标的的近日明细:")
sym = con.execute(
    "SELECT symbol FROM daily_bar WHERE trade_date >= '2026-07-01' "
    "GROUP BY symbol HAVING COUNT(*) > COUNT(DISTINCT trade_date) LIMIT 1").fetchone()
if sym:
    for r in con.execute(
            "SELECT trade_date, data_version, source, close FROM daily_bar "
            "WHERE symbol=? AND trade_date >= '2026-09-20' ORDER BY trade_date, data_version",
            (sym[0],)):
        print("  ", r)
con.close()
