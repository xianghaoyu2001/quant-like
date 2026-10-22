# -*- coding: utf-8 -*-
"""Small DB query helper (read-only). Usage: python research/_q.py "<SQL>" """
import sqlite3
import sys

DB = r"E:\aiq-portable\data\aiq.db"
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
con.text_factory = lambda b: b.decode("utf-8", "replace")
sql = sys.argv[1] if len(sys.argv) > 1 else (
    "SELECT cycle_id,n_universe,n_recs,status,error,ts,profile FROM cycle_log "
    "ORDER BY rowid DESC LIMIT 5")
cur = con.execute(sql)
cols = [d[0] for d in cur.description] if cur.description else []
rows = cur.fetchall()
print(" | ".join(cols))
for r in rows:
    print(" | ".join("" if v is None else str(v) for v in r))
con.close()
