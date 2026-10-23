import sqlite3

DB = "file:E:/aiq-portable/data/aiq.db?mode=ro"
con = sqlite3.connect(DB, uri=True)
con.row_factory = sqlite3.Row

rows = con.execute("SELECT ts, COUNT(*) n FROM signal GROUP BY ts ORDER BY ts").fetchall()
print("cycles:", len(rows), rows[0]["ts"], "->", rows[-1]["ts"])
byday = {}
for r in rows:
    d = str(r["ts"])[:10]
    byday.setdefault(d, []).append((str(r["ts"])[11:19], r["n"]))
print("trading days:", len(byday))
for d in sorted(byday):
    print(d, byday[d])

print("\n== score stats ==")
r = con.execute("SELECT MIN(ml_score), AVG(ml_score), MAX(ml_score), "
                "MIN(raw_score), AVG(raw_score), MAX(raw_score), COUNT(*) "
                "FROM signal").fetchone()
print(dict(r))
print("raw_score null:", con.execute(
    "SELECT SUM(raw_score IS NULL), COUNT(*) FROM signal").fetchone()[:])
print("\n== per-date universe ==")
for r in con.execute(
        "SELECT substr(ts,1,10) d, COUNT(DISTINCT symbol) ns FROM signal "
        "GROUP BY d ORDER BY d LIMIT 5"):
    print(dict(r))
con.close()
