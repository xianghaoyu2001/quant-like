import sqlite3
con = sqlite3.connect(r"file:E:\aiq-portable\data\aiq.db?mode=ro", uri=True)
print("=== 索引（含新加的）===")
for r in con.execute("SELECT name, tbl_name, sql FROM sqlite_master WHERE type='index' AND sql IS NOT NULL ORDER BY tbl_name"):
    print(f"{r[1]:20s} {r[0]:34s} {r[2][:80]}")
print("\n=== 表规模 ===")
for t in ("signal","prediction","daily_bar","daily_valuation","paper_equity","paper_position","paper_trade","recommendation","cycle_log","model_registry","backtest_run","agent_verdict","push_log","llm_cost_daily"):
    try:
        print(f"{t:18s} {con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]:>9d}")
    except Exception as e:
        print(t, "ERR", e)
import time
for sql in ("SELECT MAX(trade_date) FROM daily_bar",
            "SELECT MAX(trade_date) FROM daily_valuation WHERE pe_ttm IS NOT NULL",
            "SELECT model_version FROM prediction ORDER BY ts DESC LIMIT 1"):
    t0=time.perf_counter(); con.execute(sql).fetchone(); print(f"{(time.perf_counter()-t0)*1000:8.1f} ms  {sql}")
print("\nEXPLAIN daily_valuation MAX:")
for x in con.execute("EXPLAIN QUERY PLAN SELECT MAX(trade_date) FROM daily_valuation WHERE pe_ttm IS NOT NULL"): print("  ", x[3])
print("EXPLAIN daily_bar MAX:")
for x in con.execute("EXPLAIN QUERY PLAN SELECT MAX(trade_date) FROM daily_bar"): print("  ", x[3])
con.close()
