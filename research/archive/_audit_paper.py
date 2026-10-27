# -*- coding: utf-8 -*-
import sqlite3, sys, json
db = sys.argv[1] if len(sys.argv) > 1 else r"E:\aiq-portable\data\aiq.db"
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
con.text_factory = lambda b: b.decode("utf-8", "replace")
cur = con.cursor()

for t in ("paper_equity", "paper_trade", "paper_account", "backtest_run"):
    print(f"== {t} cols:", [r[1] for r in cur.execute(f'PRAGMA table_info("{t}")')])

print("\n== paper_account")
for r in cur.execute("SELECT * FROM paper_account"):
    print("  ", r)

print("\n== paper_equity first/last 5")
rows = list(cur.execute("SELECT * FROM paper_equity ORDER BY rowid"))
print("  n =", len(rows))
for r in rows[:3]:
    print("   first:", r)
for r in rows[-5:]:
    print("   last :", r)

print("\n== paper_trade last 12")
for r in cur.execute("SELECT * FROM paper_trade ORDER BY rowid DESC LIMIT 12"):
    print("  ", r)

print("\n== paper_trade by action")
for r in cur.execute("SELECT action, COUNT(*), SUM(qty), SUM(price*qty) FROM paper_trade GROUP BY action"):
    print("  ", r)

# portfolio value from last equity row
if rows:
    last = dict(zip([d[0] for d in cur.execute("SELECT * FROM paper_equity LIMIT 0").description], rows[-1]))
    print("\n  last equity dict:", last)

print("\n== run #30 full metrics")
r = cur.execute("SELECT metrics_json, curve_json FROM backtest_run WHERE rowid=30").fetchone()
if r:
    m = json.loads(r[0] or "{}")
    print("  metrics:", json.dumps(m, ensure_ascii=False)[:1500])
    try:
        c = json.loads(r[1] or "{}")
        print("  curve keys:", list(c)[:10] if isinstance(c, dict) else type(c))
    except Exception as e:
        print("  curve parse err", e)
con.close()
