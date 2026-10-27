# -*- coding: utf-8 -*-
"""Source-mix history of daily_bar: is the DB a consistent price-adjustment basis?"""
import sqlite3, sys
import pandas as pd
db = sys.argv[1] if len(sys.argv) > 1 else r"E:\aiq-portable\data\aiq.db"
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
con.text_factory = lambda b: b.decode("utf-8", "replace")

print("== source share by month (2026)")
q = pd.read_sql(
    "SELECT substr(trade_date,1,7) m, source, COUNT(*) n FROM daily_bar "
    "WHERE trade_date>='2025-06-01' GROUP BY m, source ORDER BY m", con)
piv = q.pivot(index="m", columns="source", values="n").fillna(0).astype(int)
print(piv.to_string())

print("\n== all-time source share")
print(pd.read_sql("SELECT source, COUNT(*) n FROM daily_bar GROUP BY source ORDER BY n DESC", con).to_string(index=False))

print("\n== date range per source")
print(pd.read_sql("SELECT source, MIN(trade_date) a, MAX(trade_date) b, COUNT(*) n, "
                  "COUNT(DISTINCT symbol) syms FROM daily_bar GROUP BY source", con).to_string(index=False))

print("\n== sample: one symbol across the source boundary (600000)")
print(pd.read_sql("SELECT trade_date, close, source FROM daily_bar WHERE symbol='600000' "
                  "AND trade_date>='2026-09-15' ORDER BY trade_date", con).to_string(index=False))

print("\n== count of distinct data_version")
print(pd.read_sql("SELECT data_version, COUNT(*) n, MIN(trade_date) a, MAX(trade_date) b "
                  "FROM daily_bar GROUP BY data_version", con).to_string(index=False))
con.close()
