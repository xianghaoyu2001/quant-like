# -*- coding: utf-8 -*-
"""task-11 探查二：索引 / 同一标的重复买入 / 窗口可用性。"""
import sqlite3

DB = "file:E:/aiq-portable/data/aiq.db?mode=ro"
con = sqlite3.connect(DB, uri=True)
con.row_factory = sqlite3.Row

print("daily_bar indexes:")
for r in con.execute("PRAGMA index_list(daily_bar)"):
    print("  ", tuple(r))
print("recommendation indexes:")
for r in con.execute("PRAGMA index_list(recommendation)"):
    print("  ", tuple(r))

rows = con.execute(
    "SELECT symbol, ts, profile FROM recommendation "
    "WHERE action='buy' AND profile IN ('star','main') ORDER BY ts").fetchall()
print("\nbuy 笔数:", len(rows), " distinct symbols:", len({r['symbol'] for r in rows}))
dup = con.execute(
    "SELECT symbol, COUNT(*) c FROM recommendation "
    "WHERE action='buy' AND profile IN ('star','main') "
    "GROUP BY symbol HAVING c > 1 ORDER BY c DESC LIMIT 8").fetchall()
print("同标的多笔:", [tuple(r) for r in dup])
print("\nprofile 分布:", dict(con.execute(
    "SELECT profile, COUNT(*) FROM recommendation WHERE action='buy' "
    "AND profile IN ('star','main') GROUP BY profile").fetchall()))
con.close()
