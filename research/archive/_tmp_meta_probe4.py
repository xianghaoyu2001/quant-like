import sqlite3

DB = "file:E:/aiq-portable/data/aiq.db?mode=ro"
con = sqlite3.connect(DB, uri=True)
con.row_factory = sqlite3.Row

print("== daily_bar data_version ==")
for r in con.execute("SELECT data_version, COUNT(*) n, MIN(trade_date) d0, "
                     "MAX(trade_date) d1 FROM daily_bar GROUP BY data_version"):
    print(dict(r))
print("\n== daily_valuation data_version ==")
for r in con.execute("SELECT data_version, COUNT(*) n FROM daily_valuation "
                     "GROUP BY data_version"):
    print(dict(r))
print("\n== signal.profile ==")
for r in con.execute("SELECT profile, COUNT(*) n, COUNT(DISTINCT ts) nt "
                     "FROM signal GROUP BY profile"):
    print(dict(r))
print("\n== last cycle per day: rows ==")
rows = con.execute(
    "SELECT substr(ts,1,10) d, ts, COUNT(*) n, SUM(ml_score>0.95) hi, "
    "AVG(ml_score) avg_score, AVG(raw_score) avg_raw FROM signal "
    "GROUP BY ts ORDER BY ts").fetchall()
last = {}
for r in rows:
    prev = last.get(r["d"])
    if prev is None or r["n"] >= 3000:
        if prev is None or r["n"] >= prev["n"]:
            last[r["d"]] = r
for d in sorted(last):
    r = last[d]
    print(f"{d} {str(r['ts'])[11:19]} n={r['n']} hi={r['hi']} "
          f"avg_ml={r['avg_score']:.3f} avg_raw={r['avg_raw']}")
con.close()
