# -*- coding: utf-8 -*-
"""Decision-funnel forensics: signal/recommendation history, buy funnel, model usage."""
import sqlite3, sys, os, json
from collections import Counter

db = sys.argv[1] if len(sys.argv) > 1 else r"E:\aiq-portable\data\aiq.db"
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
con.text_factory = lambda b: b.decode("utf-8", "replace")
cur = con.cursor()

def cols(t):
    return [r[1] for r in cur.execute(f'PRAGMA table_info("{t}")')]

print("== signal cols:", cols("signal"))
print("== recommendation cols:", cols("recommendation"))
print("== prediction cols:", cols("prediction"))
print("== paper_position cols:", cols("paper_position"))

print("\n== cycle_log: recs per day (last 40 cycles)")
for row in cur.execute("""SELECT cycle_id, n_universe, n_recs, status, substr(ts,1,16)
                          FROM cycle_log ORDER BY rowid DESC LIMIT 40"""):
    print("  ", row[4], "uni=%d recs=%d %s" % (row[1] or 0, row[2] or 0, row[3]))

print("\n== cycle_log: n_recs distribution over all time")
c = Counter((r[0] or 0) for r in cur.execute("SELECT n_recs FROM cycle_log"))
print("  ", dict(sorted(c.items())))
print("  first/last cycle with recs>0:")
r = cur.execute("SELECT ts, n_recs FROM cycle_log WHERE n_recs>0 ORDER BY rowid DESC LIMIT 1").fetchone()
print("   last:", r)
r = cur.execute("SELECT ts, n_recs FROM cycle_log WHERE n_recs>0 ORDER BY rowid ASC LIMIT 1").fetchone()
print("   first:", r)

print("\n== signal.action distribution (all time)")
for row in cur.execute("SELECT action, COUNT(*) FROM signal GROUP BY action ORDER BY 2 DESC LIMIT 20"):
    print("  ", row)

print("\n== signal.action by date (last 10 dates)")
for row in cur.execute("""SELECT substr(ts,1,10) d, action, COUNT(*) c FROM signal
                          GROUP BY d, action ORDER BY d DESC LIMIT 30"""):
    print("  ", row)

print("\n== recommendation by day")
for row in cur.execute("""SELECT substr(ts,1,10) d, action, COUNT(*) c FROM recommendation
                          GROUP BY d, action ORDER BY d DESC LIMIT 40"""):
    print("  ", row)

print("\n== paper_position live")
for row in cur.execute("SELECT * FROM paper_position"):
    print("  ", row)

print("\n== latest 5 recommendation rows")
for row in cur.execute("SELECT * FROM recommendation ORDER BY rowid DESC LIMIT 5"):
    print("  ", row)

print("\n== app_state")
for row in cur.execute("SELECT * FROM app_state"):
    print("  ", row)

print("\n== model_registry status counts")
for row in cur.execute("SELECT status, kind, COUNT(*) FROM model_registry GROUP BY status, kind"):
    print("  ", row)

con.close()
