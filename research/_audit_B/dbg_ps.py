# -*- coding: utf-8 -*-
"""调试：ps_ttm 到底有没有值。"""
import sqlite3

con = sqlite3.connect("file:E:/aiq-portable/data/aiq.db?mode=ro", uri=True)
con.row_factory = sqlite3.Row

print("全表:", dict(con.execute(
    "SELECT COUNT(*) n, COUNT(ps_ttm) ps FROM daily_valuation").fetchone()))
print("按版本:")
for r in con.execute("SELECT data_version, COUNT(*) n, COUNT(ps_ttm) ps "
                     "FROM daily_valuation GROUP BY 1"):
    print("  ", dict(r))
print("近 120 天:", dict(con.execute(
    "SELECT COUNT(*) n, COUNT(ps_ttm) ps FROM daily_valuation "
    "WHERE trade_date>='2026-06-24'").fetchone()))
print("非空样例行:")
for r in con.execute("SELECT * FROM daily_valuation WHERE ps_ttm IS NOT NULL LIMIT 5"):
    print("  ", dict(r))
print("MAX(trade_date):", dict(con.execute(
    "SELECT MAX(trade_date) mx FROM daily_valuation").fetchone()))
con.close()
