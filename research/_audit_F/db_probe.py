"""只读探针：统计关键表规模与推送/成本现状。不写库。"""
import sqlite3
import sys

DB = r"E:\aiq-portable\data\aiq.db"
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
con.row_factory = sqlite3.Row
cur = con.cursor()


def rows(sql, params=()):
    try:
        return [dict(r) for r in cur.execute(sql, params).fetchall()]
    except Exception as e:  # noqa: BLE001
        return [{"err": str(e)}]


print("=== 表规模 ===")
for t in ("signal", "prediction", "agent_verdict", "push_log", "llm_cost_daily",
          "news", "news_sentiment", "recommendation", "daily_bar", "realtime_snapshot",
          "cycle_log", "paper_trade", "alert_log", "daily_valuation"):
    r = rows(f"SELECT COUNT(*) n FROM {t}")
    print(f"{t:20s} {r[0].get('n', r[0].get('err'))}")

print("\n=== 索引清单 ===")
for r in rows("SELECT name, tbl_name, sql FROM sqlite_master WHERE type='index'"):
    print(f"{r['tbl_name']:16s} {r['name']:32s} {(r['sql'] or '')[:90]}")

print("\n=== push_log 最近 25 条 ===")
for r in rows("SELECT id, ts, channel, status, substr(title,1,40) t FROM push_log ORDER BY id DESC LIMIT 25"):
    print(f"{r['id']:6d} {r['ts'][:19]} {r['channel']:8s} {r['status']:8s} {r['t']}")

print("\n=== push_log 按渠道/状态汇总 ===")
for r in rows("SELECT channel, status, COUNT(*) n, MIN(substr(ts,1,10)) d0, MAX(substr(ts,1,10)) d1 "
              "FROM push_log GROUP BY channel, status ORDER BY n DESC"):
    print(f"{r['channel']:8s} {r['status']:8s} n={r['n']:5d}  {r['d0']} ~ {r['d1']}")

print("\n=== llm_cost_daily 最近 20 天 ===")
for r in rows("SELECT date, model, prompt_tokens, completion_tokens, round(cost_rmb,4) c, calls "
              "FROM llm_cost_daily ORDER BY date DESC LIMIT 20"):
    print(f"{r['date']} {r['model'][:28]:28s} pin={r['prompt_tokens']:8d} pout={r['completion_tokens']:7d} "
          f"cost={r['c']:8.4f} calls={r['calls']}")

print("\n=== llm_cost_daily 日汇总（近 30 天，含单日超 20 元判定）===")
for r in rows("SELECT date, round(SUM(cost_rmb),3) c, SUM(calls) n FROM llm_cost_daily "
              "GROUP BY date ORDER BY date DESC LIMIT 30"):
    flag = "  <== OVER 20" if (r["c"] or 0) >= 20 else ""
    print(f"{r['date']} cost={r['c']:8.3f} calls={r['n']:5d}{flag}")

print("\n=== cycle_log 最近 12 ===")
for r in rows("SELECT cycle_id, ts, n_universe, n_recs, status, substr(COALESCE(error,''),1,60) e "
              "FROM cycle_log ORDER BY ts DESC LIMIT 12"):
    print(f"{r['ts'][:19]} {r['cycle_id'][:34]:34s} uni={r['n_universe']} recs={r['n_recs']} "
          f"{r['status']:8s} {r['e']}")

print("\n=== agent_verdict 按日 ===")
for r in rows("SELECT substr(ts,1,10) d, COUNT(*) n, COUNT(DISTINCT symbol) s FROM agent_verdict "
              "GROUP BY d ORDER BY d DESC LIMIT 10"):
    print(f"{r['d']} rows={r['n']:4d} symbols={r['s']}")

print("\n=== news_sentiment 版本 ===")
for r in rows("SELECT model_version, COUNT(*) n FROM news_sentiment GROUP BY model_version "
              "ORDER BY n DESC LIMIT 10"):
    print(f"{r['model_version'][:36]:36s} {r['n']}")

print("\n=== news_sentiment 多版本同 news_id 数 ===")
for r in rows("SELECT COUNT(*) n FROM (SELECT news_id FROM news_sentiment GROUP BY news_id HAVING COUNT(*)>1)"):
    print("news_id 有多版本的行数:", r["n"])

print("\n=== recommendation 最近 5 周期 ===")
for r in rows("SELECT cycle_id, COUNT(*) n, SUM(pushed_flag) p, MAX(push_channel) ch "
              "FROM recommendation GROUP BY cycle_id ORDER BY MAX(ts) DESC LIMIT 5"):
    print(f"{r['cycle_id'][:34]:34s} n={r['n']:4d} pushed={r['p']} ch={r['ch']}")

print("\n=== paper 状态 ===")
for r in rows("SELECT * FROM paper_account"):
    print(dict(r))
for r in rows("SELECT symbol, qty, avg_cost, last_price, buy_date, peak_price FROM paper_position"):
    print(dict(r))

print("\n=== signal 表最早/最晚 ===")
for r in rows("SELECT MIN(ts) a, MAX(ts) b, COUNT(DISTINCT cycle_id) c FROM signal"):
    print(dict(r))

print("\n=== app_state ===")
for r in rows("SELECT * FROM app_state"):
    print(dict(r))

con.close()
