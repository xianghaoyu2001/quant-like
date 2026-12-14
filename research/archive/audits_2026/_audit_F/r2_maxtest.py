import sqlite3, time
con = sqlite3.connect(r"file:E:\aiq-portable\data\aiq.db?mode=ro", uri=True)
cands = [
 ("bar MAX", "SELECT MAX(trade_date) FROM daily_bar"),
 ("bar MAX 30d", "SELECT MAX(trade_date) FROM daily_bar WHERE trade_date>=date('now','-30 day')"),
 ("bar 最新行", "SELECT trade_date FROM daily_bar ORDER BY trade_date DESC LIMIT 1"),
 ("val MAX", "SELECT MAX(trade_date) FROM daily_valuation"),
 ("val MAX pe", "SELECT MAX(trade_date) FROM daily_valuation WHERE pe_ttm IS NOT NULL"),
 ("val 有pe的最新日(子查询)", "SELECT MAX(trade_date) FROM daily_valuation WHERE trade_date>=(SELECT MAX(trade_date) FROM daily_valuation)-'3 day' AND pe_ttm IS NOT NULL"),
 ("snapshot MAX", "SELECT MAX(ts) FROM realtime_snapshot"),
 ("signal 最新 cycle", "SELECT cycle_id FROM signal WHERE profile='star' ORDER BY ts DESC LIMIT 1"),
 ("prediction 最新(按date)", "SELECT MAX(date) FROM prediction WHERE profile='star'"),
 ("prediction 最新模型", "SELECT model_version FROM prediction ORDER BY date DESC LIMIT 1"),
]
for name, sql in cands:
    best = 1e9
    for _ in range(3):
        t0=time.perf_counter(); r=con.execute(sql).fetchone(); best=min(best,(time.perf_counter()-t0)*1000)
    print(f"{best:8.1f} ms  {name:28s} -> {r[0]}")
con.close()
