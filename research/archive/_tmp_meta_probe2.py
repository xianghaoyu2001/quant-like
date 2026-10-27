import sqlite3

import pandas as pd

DB = "file:E:/aiq-portable/data/aiq.db?mode=ro"
con = sqlite3.connect(DB, uri=True)
con.row_factory = sqlite3.Row

print("== distinct prediction dates (all versions) ==")
rows = con.execute(
    "SELECT date, COUNT(DISTINCT model_version) nv, COUNT(*) n FROM prediction "
    "GROUP BY date ORDER BY date").fetchall()
print("n dates:", len(rows), "first:", rows[0][0], "last:", rows[-1][0])
for r in rows:
    print(f"  {r['date']}  versions={r['nv']}  rows={r['n']}")

print("\n== signal table ==")
print([r[1] for r in con.execute("PRAGMA table_info(signal)")])
print(con.execute("SELECT COUNT(*), COUNT(DISTINCT ts), COUNT(DISTINCT symbol), "
                  "SUM(ml_score IS NOT NULL) FROM signal").fetchone()[:])
for r in con.execute("SELECT ts, COUNT(*) n, SUM(ml_score IS NOT NULL) nm "
                     "FROM signal GROUP BY ts ORDER BY ts DESC LIMIT 8"):
    print(dict(r))

print("\n== cycle_log ==")
print([r[1] for r in con.execute("PRAGMA table_info(cycle_log)")])
for r in con.execute("SELECT cycle_id, ts, n_universe, n_recs, status "
                     "FROM cycle_log ORDER BY ts DESC LIMIT 6"):
    print(dict(r))

print("\n== trading calendar tail ==")
cal = [r[0] for r in con.execute(
    "SELECT DISTINCT trade_date FROM daily_bar WHERE trade_date >= '2026-06-01' "
    "ORDER BY trade_date")]
print(len(cal), cal[:3], "...", cal[-5:])
con.close()
