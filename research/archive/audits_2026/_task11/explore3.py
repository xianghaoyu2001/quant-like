# -*- coding: utf-8 -*-
"""task-11 探查三：daily_bar 主键/重复行。"""
import sqlite3

con = sqlite3.connect("file:E:/aiq-portable/data/aiq.db?mode=ro", uri=True)
sql = con.execute("SELECT sql FROM sqlite_master WHERE name='daily_bar'").fetchone()[0]
print(sql[:600])
n_dup = con.execute(
    "SELECT COUNT(*) FROM (SELECT symbol, trade_date FROM daily_bar "
    "GROUP BY 1,2 HAVING COUNT(*) > 1)").fetchone()[0]
print("duplicate (symbol, trade_date) groups:", n_dup)
rows = con.execute(
    "SELECT symbol, trade_date, COUNT(*) c, GROUP_CONCAT(data_version) dv "
    "FROM daily_bar WHERE symbol='600001' GROUP BY 1,2 HAVING c > 1 LIMIT 5").fetchall()
print("600001 dup sample:", rows)
con.close()
