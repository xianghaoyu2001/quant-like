# -*- coding: utf-8 -*-
import sqlite3

DB = r"E:\aiq-portable\data\aiq.db"
c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
print("versions:", c.execute(
    "SELECT data_version, COUNT(*), MIN(trade_date), MAX(trade_date) "
    "FROM daily_bar GROUP BY data_version").fetchall())
print("range v1:", c.execute(
    "SELECT COUNT(*) FROM daily_bar WHERE data_version='v1' "
    "AND trade_date >= '2026-05-01' AND trade_date <= '2026-10-22'").fetchone())
print("sample:", c.execute(
    "SELECT symbol, trade_date, open, close, data_version FROM daily_bar "
    "WHERE data_version='v1' ORDER BY trade_date DESC LIMIT 3").fetchall())
print("tables like daily:", c.execute(
    "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'daily%'").fetchall())
c.close()
