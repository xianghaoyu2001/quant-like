import sqlite3
con = sqlite3.connect(r"file:E:\aiq-portable\data\aiq.db?mode=ro", uri=True)
con.row_factory = sqlite3.Row
for t in ("signal","recommendation","prediction","cycle_log","backtest_run"):
    print(f"=== {t} profile 分布 ===")
    for r in con.execute(f"SELECT COALESCE(profile,'<NULL>') p, COUNT(*) n, MIN(ts) a, MAX(ts) b FROM {t} GROUP BY p" if t not in ("prediction",) else f"SELECT COALESCE(profile,'<NULL>') p, COUNT(*) n, MIN(date) a, MAX(date) b FROM {t} GROUP BY p"):
        print("  ", dict(r))
print("\n=== 最近 8 个周期（cycle_log 带 profile）===")
for r in con.execute("SELECT cycle_id, ts, n_universe, n_recs, status, profile FROM cycle_log ORDER BY ts DESC LIMIT 8"):
    print("  ", dict(r))
print("\n=== 最近 6 条 recommendation ===")
for r in con.execute("SELECT cycle_id, ts, symbol, action, confidence, pushed_flag, profile FROM recommendation ORDER BY ts DESC LIMIT 6"):
    print("  ", dict(r))
print("\n=== signal 最近周期按 profile 行数 ===")
for r in con.execute("SELECT cycle_id, profile, COUNT(*) n, SUM(is_candidate) c FROM signal WHERE cycle_id LIKE 'cyc_2026102%' GROUP BY cycle_id, profile ORDER BY cycle_id DESC LIMIT 10"):
    print("  ", dict(r))
print("\n=== prediction 最近 6 个 date/model/profile ===")
for r in con.execute("SELECT date, model_version, profile, COUNT(*) n, MAX(ts) ts FROM prediction GROUP BY date, model_version ORDER BY date DESC LIMIT 6"):
    print("  ", dict(r))
con.close()
