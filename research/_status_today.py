# -*- coding: utf-8 -*-
"""会话收尾状态核查（只读）：今天实盘周期是否用上了分轨模型 + 是否出了信号。"""
import sqlite3

DB = r"E:\aiq-portable\data\aiq.db"
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
con.text_factory = lambda b: b.decode("utf-8", "replace")


def rows(sql, params=()):
    cur = con.execute(sql, params)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


print("== 今日周期（cycle_log）")
for r in rows("SELECT cycle_id,n_universe,n_recs,status,error,substr(ts,12,8) t "
              "FROM cycle_log WHERE ts>='2026-10-23' ORDER BY rowid"):
    print(f"  {r['t']}  uni={r['n_universe']:5d}  recs={r['n_recs']:2d}  "
          f"{r['status']}  {(r['error'] or '')[:80]}")

print("\n== 今日 prediction 按 profile")
for r in rows("SELECT profile, COUNT(*) n, COUNT(DISTINCT date) d, "
              "COUNT(DISTINCT model_version) mv FROM prediction WHERE ts>='2026-10-23' "
              "GROUP BY profile"):
    print(f"  profile={str(r['profile']):6s} 行={r['n']:6d} 日={r['d']} 模型数={r['mv']}")
print("  用到的模型版本：")
for r in rows("SELECT model_version, profile, COUNT(*) n FROM prediction "
              "WHERE ts>='2026-10-23' GROUP BY model_version, profile ORDER BY n DESC"):
    print(f"    {r['model_version']:26s} profile={str(r['profile']):6s} {r['n']}")

print("\n== 今日 signal 按 profile × action")
for r in rows("SELECT profile, action, COUNT(*) n FROM signal WHERE ts>='2026-10-23' "
              "GROUP BY profile, action ORDER BY profile, n DESC"):
    print(f"  profile={str(r['profile']):6s} {r['action']:5s} {r['n']:6d}")

print("\n== 今日 recommendation（实际推送的买卖）")
for r in rows("SELECT substr(ts,12,5) t, profile, symbol, action, ref_price, target_qty, "
              "confidence, substr(reasons_json,1,70) rs FROM recommendation "
              "WHERE ts>='2026-10-23' ORDER BY rowid"):
    print(f"  {r['t']} [{str(r['profile']):5s}] {r['action']:4s} {r['symbol']} "
          f"px={r['ref_price']} qty={r['target_qty']} conf={r['confidence']} {r['rs']}")

print("\n== 分轨账本现状")
for r in rows("SELECT profile,name,cash,market_value,total_asset FROM paper_account "
              "ORDER BY id"):
    ta = r["total_asset"] or 0
    print(f"  {str(r['profile']):6s} {r['name']:10s} 现金 {r['cash']:>12,.0f} "
          f"市值 {r['market_value']:>12,.0f} 总 {ta:>12,.0f}")

print("\n== 今日成交（paper_trade）")
n = rows("SELECT COUNT(*) c FROM paper_trade WHERE ts>='2026-10-23'")[0]["c"]
print(f"  成交 {n} 笔")
for r in rows("SELECT substr(ts,12,5) t, profile, symbol, side, price, qty "
              "FROM paper_trade WHERE ts>='2026-10-23' ORDER BY rowid LIMIT 20"):
    print(f"  {r['t']} [{str(r['profile']):5s}] {r['side']:4s} {r['symbol']} "
          f"{r['price']} x {r['qty']}")

print("\n== 今日持仓")
for r in rows("SELECT profile, symbol, qty, avg_cost, last_price, buy_date FROM paper_position "
              "ORDER BY profile, symbol"):
    print(f"  [{str(r['profile']):5s}] {r['symbol']} {r['qty']}股 "
          f"成本{r['avg_cost']:.2f} 现价{r['last_price']} 建于{r['buy_date']}")

print("\n== 推送记录")
for r in rows("SELECT substr(ts,1,19) t, channel, status, substr(title,1,40) title "
              "FROM push_log WHERE ts>='2026-10-23' ORDER BY rowid"):
    print(f"  {r['t']} {r['channel']:8s} {r['status']:8s} {r['title']}")

print("\n== LLM 成本（应为 0，已关闭）")
for r in rows("SELECT date, SUM(cost_rmb) c FROM llm_cost_daily WHERE date>='2026-10-23' "
              "GROUP BY date"):
    print("  ", r)
con.close()
