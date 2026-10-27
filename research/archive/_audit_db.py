# -*- coding: utf-8 -*-
"""Inspect the AIQ sqlite DB: tables, row counts, date coverage, model registry."""
import sqlite3, sys, os, json

db = sys.argv[1] if len(sys.argv) > 1 else r"E:\aiq-portable\data\aiq.db"
print("DB:", db, os.path.getsize(db) / 1024**2, "MB")
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
con.text_factory = lambda b: b.decode("utf-8", "replace")
cur = con.cursor()

tabs = [r[0] for r in cur.execute(
    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
print("\n== tables:", len(tabs))
for t in tabs:
    try:
        n = cur.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
    except Exception as e:
        n = f"ERR {e}"
    print(f"  {t:32s} {n}")

# date coverage for bar-like tables
print("\n== date coverage")
for t in tabs:
    cols = [r[1] for r in cur.execute(f'PRAGMA table_info("{t}")')]
    dcol = next((c for c in ("trade_date", "date", "as_of", "created_at",
                             "publish_time", "ts") if c in cols), None)
    if not dcol:
        continue
    try:
        lo, hi, n = cur.execute(
            f'SELECT MIN({dcol}), MAX({dcol}), COUNT({dcol}) FROM "{t}"').fetchone()
        print(f"  {t:32s} {dcol:12s} {lo} .. {hi}  n={n}")
    except Exception as e:
        print(f"  {t:32s} {dcol:12s} ERR {e}")

print("\n== model_registry")
try:
    cols = [r[1] for r in cur.execute("PRAGMA table_info(model_registry)")]
    print("  cols:", cols)
    for row in cur.execute("SELECT * FROM model_registry ORDER BY rowid DESC LIMIT 12"):
        print("   ", row)
except Exception as e:
    print("  ERR", e)

print("\n== distinct symbols per board prefix (daily_bar)")
try:
    for pre in ("688", "689", "300", "301", "600", "601", "603", "605", "000", "001", "002", "003"):
        n = cur.execute(
            "SELECT COUNT(DISTINCT symbol) FROM daily_bar WHERE symbol LIKE ?",
            (pre + "%",)).fetchone()[0]
        print(f"  {pre}: {n}")
except Exception as e:
    print("  ERR", e)

print("\n== latest cycle_log")
try:
    cols = [r[1] for r in cur.execute("PRAGMA table_info(cycle_log)")]
    print("  cols:", cols)
    for row in cur.execute("SELECT * FROM cycle_log ORDER BY rowid DESC LIMIT 8"):
        print("   ", row)
except Exception as e:
    print("  ERR", e)
con.close()
