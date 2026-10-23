import sqlite3
con = sqlite3.connect(r"file:E:\aiq-portable\data\aiq.db?mode=ro", uri=True)
for r in con.execute("SELECT COALESCE(profile,'<NULL>') p, COUNT(*) n, MIN(start) a, MAX(end) b FROM backtest_run GROUP BY p"):
    print(dict(r) if hasattr(r,'keys') else r)
print("--- 最近 4 条 backtest_run")
for r in con.execute("SELECT run_id, start, end, profile, status, note FROM backtest_run ORDER BY start DESC LIMIT 4"):
    print(r)
print("--- paper_equity 空？", con.execute("SELECT COUNT(*) FROM paper_equity").fetchone()[0])
print("--- app_state", [tuple(x) for x in con.execute("SELECT * FROM app_state")])
con.close()
