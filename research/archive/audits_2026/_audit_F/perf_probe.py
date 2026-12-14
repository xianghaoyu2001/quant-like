"""只读性能/结构探针：面板关键 SQL 耗时 + 表结构事实。不写库。"""
import sqlite3
import time

DB = r"E:\aiq-portable\data\aiq.db"
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
con.row_factory = sqlite3.Row
cur = con.cursor()


def q(sql, params=()):
    t0 = time.perf_counter()
    rows = cur.execute(sql, params).fetchall()
    dt = (time.perf_counter() - t0) * 1000
    return dt, rows


print("=== 结构事实 ===")
for t in ("daily_bar", "daily_valuation", "recommendation", "signal", "prediction"):
    sql = cur.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (t,)).fetchone()
    print(f"--- {t}\n{(sql['sql'] or '')[:320]}\n")

print("=== data_version 分布 (daily_bar) ===")
for r in q("SELECT data_version, COUNT(*) n, MIN(trade_date) a, MAX(trade_date) b FROM daily_bar GROUP BY data_version"):
    print(dict(r[1][0]) if False else dict(q("SELECT data_version, COUNT(*) n, MIN(trade_date) a, MAX(trade_date) b FROM daily_bar GROUP BY data_version")[1][0]))

print("\n=== 情绪/事件源表规模 ===")
for t in ("fund_flow_daily", "limit_up_pool", "lhb_record", "paper_equity", "news", "news_sentiment"):
    print(t, q(f"SELECT COUNT(*) n FROM {t}")[1][0]["n"])

print("\n=== realtime_snapshot 快照批次数 ===")
print(dict(q("SELECT COUNT(DISTINCT ts) b, MIN(ts) a, MAX(ts) z FROM realtime_snapshot")[1][0]))

print("\n=== 面板关键 SQL 耗时（只读，单次） ===")
tests = [
    ("prediction ORDER BY ts DESC LIMIT 1",
     "SELECT model_version FROM prediction ORDER BY ts DESC LIMIT 1", ()),
    ("prediction MAX(ts)",
     "SELECT symbol, score FROM prediction WHERE ts=(SELECT MAX(ts) FROM prediction)", ()),
    ("daily_valuation MAX(trade_date) WHERE pe_ttm",
     "SELECT MAX(trade_date) AS d FROM daily_valuation WHERE pe_ttm IS NOT NULL", ()),
    ("daily_bar MAX(trade_date)",
     "SELECT MAX(trade_date) AS d FROM daily_bar", ()),
    ("signal DISTINCT symbol ORDER BY ts DESC LIMIT 20",
     "SELECT DISTINCT symbol FROM signal ORDER BY ts DESC LIMIT 20", ()),
    ("signal WHERE cycle_id=? ORDER BY raw_score",
     "SELECT symbol, ml_score, raw_score, final_score, action FROM signal WHERE cycle_id=? ORDER BY raw_score DESC",
     ("cyc_20260930_110505_64b6a55e",)),
    ("signal WHERE symbol=? ORDER BY cycle_id DESC LIMIT 1",
     "SELECT cycle_id, final_score FROM signal WHERE symbol=? ORDER BY cycle_id DESC LIMIT 1", ("600519",)),
    ("agent_verdict substr(ts,1,10)=?",
     "SELECT symbol, action, conviction FROM agent_verdict WHERE substr(ts,1,10)=?", ("2026-09-28",)),
    ("agent_verdict cycle_id=?",
     "SELECT symbol, action, conviction FROM agent_verdict WHERE cycle_id=?",
     ("cyc_20260930_110505_64b6a55e",)),
    ("realtime_snapshot MAX(ts) 全量",
     "SELECT symbol, price FROM realtime_snapshot WHERE ts=(SELECT MAX(ts) FROM realtime_snapshot)", ()),
    ("recommendation ts>=? COUNT",
     "SELECT COUNT(*) FROM recommendation WHERE ts>=?", ("2026-10-22T00:00:00",)),
    ("recommendation 去重查询（_maybe_push）",
     "SELECT symbol, action FROM recommendation WHERE cycle_id<>? AND ts>=? AND pushed_flag=1 ORDER BY ts DESC LIMIT 50",
     ("x", "2026-09-30T00:00:00")),
    ("push_log COUNT ok since",
     "SELECT COUNT(*) FROM push_log WHERE ts>=? AND status='ok'", ("2026-09-30 00:00:00",)),
    ("llm_cost_daily SUM date=?",
     "SELECT SUM(cost_rmb) FROM llm_cost_daily WHERE date=?", ("2026-09-28",)),
    ("news by symbol all (as-of 视图)",
     "SELECT * FROM news WHERE symbol IN (?,?,?,?) AND publish_time!='' AND REPLACE(publish_time,' ','T')<=?",
     ("688339", "688717", "002064", "300908", "2026-09-30T13:00:00")),
    ("paper_position", "SELECT * FROM paper_position WHERE qty>0", ()),
    ("paper_equity 全量", "SELECT ts, total_asset FROM paper_equity ORDER BY ts ASC", ()),
    ("cycle_log LIMIT 200", "SELECT * FROM cycle_log ORDER BY ts DESC LIMIT 200", ()),
]
for name, sql, params in tests:
    try:
        dt, rows = q(sql, params)
        print(f"{dt:8.1f} ms  rows={len(rows):6d}  {name}")
    except Exception as e:  # noqa: BLE001
        print(f"   ERR  {name}: {e}")

print("\n=== EXPLAIN QUERY PLAN 关键几条 ===")
for name, sql, params in [
    ("prediction ORDER BY ts", "SELECT model_version FROM prediction ORDER BY ts DESC LIMIT 1", ()),
    ("signal DISTINCT symbol ORDER BY ts", "SELECT DISTINCT symbol FROM signal ORDER BY ts DESC LIMIT 20", ()),
    ("agent_verdict substr(ts)", "SELECT symbol FROM agent_verdict WHERE substr(ts,1,10)=?", ("2026-09-28",)),
    ("daily_valuation MAX", "SELECT MAX(trade_date) FROM daily_valuation WHERE pe_ttm IS NOT NULL", ()),
]:
    print(f"--- {name}")
    for r in cur.execute("EXPLAIN QUERY PLAN " + sql, params).fetchall():
        print("   ", r["detail"])

con.close()
