import sqlite3, time
con = sqlite3.connect(r"file:E:\aiq-portable\data\aiq.db?mode=ro", uri=True)
con.row_factory = sqlite3.Row
sql = ("SELECT trade_date, COUNT(*) FROM daily_bar "
       "WHERE trade_date=(SELECT MAX(trade_date) FROM daily_bar "
       "WHERE trade_date < date('now','localtime'))")
for i in range(3):
    t0=time.perf_counter(); r=con.execute(sql).fetchone(); dt=(time.perf_counter()-t0)*1000
    print(f"check_data_gap 查询 {dt:.0f} ms -> {tuple(r)}")
print("\nEXPLAIN:")
for x in con.execute("EXPLAIN QUERY PLAN " + sql):
    print("  ", x["detail"])
# 每 30 天有多少推送（按渠道）
for r in con.execute("SELECT substr(ts,1,10) d, channel, status, COUNT(*) n FROM push_log "
                     "WHERE ts>='2026-08-29' GROUP BY d, channel, status ORDER BY d"):
    print(dict(r))
