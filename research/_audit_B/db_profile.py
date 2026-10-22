# -*- coding: utf-8 -*-
"""审计用：生产库只读画像（不改库、不启停进程）。"""
from __future__ import annotations
import sqlite3, json, sys

DB = "E:/aiq-portable/data/aiq.db"
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
con.row_factory = sqlite3.Row
cur = con.cursor()

print("=== tables ===")
tabs = [r[0] for r in cur.execute(
    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
print(len(tabs), "tables")
for t in tabs:
    try:
        n = cur.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    except Exception as e:
        n = f"ERR {e}"
    print(f"  {t:28s} {n}")

def show(sql, title=None):
    print(f"\n=== {title or sql} ===")
    try:
        rows = cur.execute(sql).fetchall()
        for r in rows[:60]:
            print("  ", dict(r))
        if len(rows) > 60:
            print(f"   ... ({len(rows)} rows)")
    except Exception as e:
        print("   ERR", e)

show("SELECT MIN(trade_date) mn, MAX(trade_date) mx, COUNT(*) n, COUNT(DISTINCT symbol) nsym FROM daily_bar", "daily_bar")
show("SELECT trade_date, COUNT(*) n FROM daily_bar WHERE trade_date >= '2026-08-20' GROUP BY trade_date ORDER BY trade_date DESC", "daily_bar 近端日行数")
show("SELECT MIN(trade_date) mn, MAX(trade_date) mx, COUNT(*) n, COUNT(DISTINCT symbol) nsym FROM daily_valuation", "daily_valuation")
show("""SELECT trade_date, COUNT(*) n,
        SUM(CASE WHEN pe_ttm IS NOT NULL THEN 1 ELSE 0 END) n_pe,
        SUM(CASE WHEN pb_mrq IS NOT NULL THEN 1 ELSE 0 END) n_pb,
        SUM(CASE WHEN ps_ttm IS NOT NULL THEN 1 ELSE 0 END) n_ps,
        SUM(CASE WHEN market_cap IS NOT NULL THEN 1 ELSE 0 END) n_cap,
        SUM(CASE WHEN turnover_rate IS NOT NULL THEN 1 ELSE 0 END) n_to
        FROM daily_valuation WHERE trade_date >= '2026-08-01'
        GROUP BY trade_date ORDER BY trade_date DESC""", "daily_valuation 近端字段覆盖")
show("SELECT MIN(trade_date) mn, MAX(trade_date) mx, COUNT(*) n FROM fund_flow_daily", "fund_flow_daily")
show("SELECT trade_date, COUNT(*) n FROM fund_flow_daily GROUP BY trade_date ORDER BY trade_date DESC LIMIT 12", "fund_flow 近端日行数")
show("SELECT COUNT(*) n FROM fund_flow_daily WHERE amount IS NULL OR amount=0", "fund_flow amount 空")
show("SELECT MIN(trade_date) mn, MAX(trade_date) mx, COUNT(*) n, COUNT(DISTINCT symbol) s FROM limit_up_pool", "limit_up_pool")
show("SELECT MIN(trade_date) mn, MAX(trade_date) mx, COUNT(*) n FROM lhb_record", "lhb_record")
show("SELECT MIN(trade_date) mn, MAX(trade_date) mx, COUNT(*) n, COUNT(DISTINCT symbol) s FROM commodity_daily", "commodity_daily")
show("SELECT symbol, COUNT(*) n, MIN(trade_date) mn, MAX(trade_date) mx FROM commodity_daily GROUP BY symbol", "commodity symbols")
show("SELECT COUNT(*) n, COUNT(DISTINCT symbol) s, MIN(announce_date) mn, MAX(announce_date) mx FROM fundamental", "fundamental")
show("""SELECT COUNT(*) n,
     SUM(CASE WHEN pe IS NOT NULL THEN 1 ELSE 0 END) pe,
     SUM(CASE WHEN pb IS NOT NULL THEN 1 ELSE 0 END) pb,
     SUM(CASE WHEN roe IS NOT NULL THEN 1 ELSE 0 END) roe,
     SUM(CASE WHEN net_profit_yoy IS NOT NULL THEN 1 ELSE 0 END) npy,
     SUM(CASE WHEN revenue_yoy IS NOT NULL THEN 1 ELSE 0 END) rev,
     SUM(CASE WHEN dividend_yield IS NOT NULL THEN 1 ELSE 0 END) div,
     SUM(CASE WHEN market_cap IS NOT NULL THEN 1 ELSE 0 END) cap
     FROM fundamental""", "fundamental 字段覆盖")
show("SELECT industry, COUNT(*) n FROM instrument WHERE industry IS NOT NULL AND industry!='' GROUP BY industry ORDER BY n DESC LIMIT 80", "行业分布")

print("\n=== 行业名 ===")
rows = cur.execute("SELECT DISTINCT industry FROM instrument WHERE industry IS NOT NULL AND industry!='' ORDER BY industry").fetchall()
inds = [r[0] for r in rows]
print(len(inds), "个行业:", inds)
cu = ("有色金属", "工业金属", "能源金属", "小金属", "有色冶炼", "金属新材料")
print("代码内 CU 行业名命中:", [c for c in cu if c in inds], " 未命中:", [c for c in cu if c not in inds])

print("\n=== instrument ===")
show("SELECT COUNT(*) n, SUM(CASE WHEN is_st=1 THEN 1 ELSE 0 END) st, SUM(CASE WHEN status='active' THEN 1 ELSE 0 END) act FROM instrument", "instrument")
show("""SELECT substr(symbol,1,3) b, COUNT(*) n FROM instrument
        WHERE status='active' GROUP BY b ORDER BY n DESC""", "板块分布")
show("SELECT * FROM model_registry ORDER BY created_at DESC LIMIT 6", "model_registry 近 6")
con.close()
