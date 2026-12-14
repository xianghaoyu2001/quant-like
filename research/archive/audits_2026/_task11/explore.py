# -*- coding: utf-8 -*-
"""task-11 探查：recommendation / daily_bar 结构（生产库只读）。"""
import sqlite3

DB = "file:E:/aiq-portable/data/aiq.db?mode=ro"
con = sqlite3.connect(DB, uri=True)
con.row_factory = sqlite3.Row


def cols(t):
    return [r[1] for r in con.execute(f"PRAGMA table_info({t})")]


print("recommendation:", cols("recommendation"))
print("daily_bar     :", cols("daily_bar"))
print("instrument    :", cols("instrument"))

print("\n-- recommendation 分布 --")
for r in con.execute("SELECT profile, action, COUNT(*) n, MIN(ts) a, MAX(ts) b "
                     "FROM recommendation GROUP BY profile, action"):
    print(dict(r))

print("\n-- buy 且 profile in (star,main) 的明细样本 --")
rows = con.execute(
    "SELECT cycle_id, ts, symbol, profile, action, ref_price, target_qty "
    "FROM recommendation WHERE action='buy' AND profile IN ('star','main') "
    "ORDER BY ts LIMIT 5").fetchall()
for r in rows:
    print(dict(r))

n = con.execute("SELECT COUNT(*) FROM recommendation WHERE action='buy' "
                "AND profile IN ('star','main')").fetchone()[0]
print("\nbuy(star/main) 总数 =", n)

print("\n-- daily_bar 覆盖 --")
print(dict(con.execute("SELECT MIN(trade_date) a, MAX(trade_date) b, COUNT(*) n "
                       "FROM daily_bar").fetchone()))

print("\n-- 交易日历样本（近 30 个交易日）--")
for r in con.execute("SELECT DISTINCT trade_date FROM daily_bar "
                     "ORDER BY trade_date DESC LIMIT 5"):
    print(r[0])
con.close()
