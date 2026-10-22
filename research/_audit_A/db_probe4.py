# -*- coding: utf-8 -*-
"""只读审计探针 4：复权基混写 / 除权跳变 / 估值覆盖 / 事件新鲜度。"""
from __future__ import annotations

import json
import sqlite3

DB = "E:/aiq-portable/data/aiq.db"
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=20)
con.row_factory = sqlite3.Row
cur = con.cursor()


def q(sql, params=()):
    return [dict(r) for r in cur.execute(sql, params).fetchall()]


def one(sql, params=()):
    r = cur.execute(sql, params).fetchall()
    return dict(r[0]) if r else None


out = {}

# 1) 日收益跳变（复用审计口径：LAG(close) 同 symbol）
cur.execute("CREATE TEMP TABLE IF NOT EXISTS ret AS "
            "SELECT symbol, trade_date, source, close, "
            "  close / LAG(close) OVER (PARTITION BY symbol ORDER BY trade_date) - 1 AS r, "
            "  LAG(source) OVER (PARTITION BY symbol ORDER BY trade_date) AS prev_src "
            "FROM daily_bar")
out["jump_gt_21"] = q(
    "SELECT COUNT(*) n, SUM(CASE WHEN source='sina_raw' THEN 1 ELSE 0 END) cur_raw, "
    "SUM(CASE WHEN prev_src='sina_raw' THEN 1 ELSE 0 END) prev_raw, "
    "SUM(CASE WHEN source<>prev_src THEN 1 ELSE 0 END) src_switch "
    "FROM ret WHERE ABS(r) > 0.21")
out["jump_gt_21_by_pair"] = q(
    "SELECT prev_src||'->'||source pair, COUNT(*) n FROM ret "
    "WHERE ABS(r) > 0.21 GROUP BY pair ORDER BY n DESC LIMIT 12")
out["jump_gt_05"] = q(
    "SELECT COUNT(*) n, SUM(CASE WHEN source<>prev_src THEN 1 ELSE 0 END) src_switch "
    "FROM ret WHERE ABS(r) > 0.05")
out["jump_dist"] = q(
    "SELECT CASE WHEN ABS(r)<=0.11 THEN '0<=11%' WHEN ABS(r)<=0.21 THEN '11-21%' "
    "WHEN ABS(r)<=0.5 THEN '21-50%' ELSE '>50%' END bucket, COUNT(*) n, "
    "SUM(CASE WHEN source<>prev_src THEN 1 ELSE 0 END) src_switch "
    "FROM ret WHERE r IS NOT NULL GROUP BY bucket")
# 每日 |ret|>21% 的行数（找污染日）
out["jump_by_date"] = q("SELECT trade_date, COUNT(*) n FROM ret WHERE ABS(r)>0.21 "
                        "GROUP BY trade_date ORDER BY n DESC LIMIT 12")

# 2) 估值覆盖：每月有多少天有 turnover / ps
out["val_monthly"] = q(
    "SELECT substr(trade_date,1,7) m, COUNT(DISTINCT trade_date) nd, "
    "COUNT(DISTINCT CASE WHEN turnover_rate IS NOT NULL THEN trade_date END) nd_tr, "
    "COUNT(DISTINCT CASE WHEN pe_ttm IS NOT NULL THEN trade_date END) nd_pe, "
    "COUNT(DISTINCT CASE WHEN market_cap IS NOT NULL THEN trade_date END) nd_mc "
    "FROM daily_valuation GROUP BY m ORDER BY m DESC LIMIT 14")

# 3) fundamental 年度覆盖
out["fund_yearly"] = q(
    "SELECT substr(report_date,1,4) y, COUNT(*) n, COUNT(DISTINCT symbol) ns, "
    "SUM(pe IS NOT NULL) pe_nn, SUM(roe IS NOT NULL) roe_nn "
    "FROM fundamental GROUP BY y ORDER BY y DESC LIMIT 12")

# 4) 事件新鲜度
out["forecast_by_month"] = q(
    "SELECT substr(announce_date,1,7) m, COUNT(*) n FROM forecast_event "
    "GROUP BY m ORDER BY m DESC LIMIT 10")
out["unlock_upcoming"] = one(
    "SELECT COUNT(*) n, MIN(unlock_date) mn FROM unlock_event WHERE unlock_date>='2026-09-30'")

# 5) paper 持仓价格新鲜度 vs 日线
out["pos_price_gap"] = q(
    "SELECT p.symbol, p.last_price, p.buy_date, "
    "(SELECT close FROM daily_bar b WHERE b.symbol=p.symbol ORDER BY trade_date DESC LIMIT 1) last_close, "
    "(SELECT trade_date FROM daily_bar b WHERE b.symbol=p.symbol ORDER BY trade_date DESC LIMIT 1) last_date "
    "FROM paper_position p")

# 6) news 重复标题（upsert_news 依赖 (symbol,url) 唯一）
out["news_dup_title"] = one(
    "SELECT COUNT(*) n FROM (SELECT symbol, title, COUNT(*) c FROM news "
    "GROUP BY symbol, title HAVING c>1)")
out["news_by_source"] = q("SELECT source, COUNT(*) n FROM news GROUP BY source")

# 7) limit_up_pool 覆盖 vs 交易日
out["zt_missing_days"] = q(
    "SELECT COUNT(*) n FROM (SELECT DISTINCT trade_date FROM daily_bar WHERE trade_date>='2026-07-20' "
    "AND trade_date NOT IN (SELECT trade_date FROM limit_up_pool))")
out["lhb_missing_days"] = q(
    "SELECT COUNT(*) n FROM (SELECT DISTINCT trade_date FROM daily_bar WHERE trade_date>='2024-01-02' "
    "AND trade_date NOT IN (SELECT trade_date FROM lhb_record))")

# 8) 920 板块的 limit_up 具体实例
out["bse_sample"] = q(
    "SELECT symbol, trade_date, close, limit_up, ROUND(limit_up/close-1,4) ratio_hint "
    "FROM daily_bar WHERE symbol LIKE '920%' AND limit_up IS NOT NULL "
    "ORDER BY trade_date DESC LIMIT 6")

# 9) 一天里 daily_bar 的可交易性字段完整度（近 10 个交易日）
out["field_completeness"] = q(
    "SELECT trade_date, COUNT(*) n, SUM(amount IS NULL) amt_null, "
    "SUM(limit_up IS NULL) lu_null, SUM(suspended=1) susp, "
    "SUM(volume IS NULL OR volume<=0) vol0 "
    "FROM daily_bar GROUP BY trade_date ORDER BY trade_date DESC LIMIT 10")

print(json.dumps(out, ensure_ascii=False, default=str, indent=1))
con.close()
