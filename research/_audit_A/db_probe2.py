# -*- coding: utf-8 -*-
"""只读审计探针 2：新鲜度 / 断档 / 缺失率 / 索引计划 / 格式一致性。"""
from __future__ import annotations

import json
import sqlite3

DB = "E:/aiq-portable/data/aiq.db"
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=15)
con.row_factory = sqlite3.Row
cur = con.cursor()


def q(sql, params=()):
    return [dict(r) for r in cur.execute(sql, params).fetchall()]


def one(sql, params=()):
    r = cur.execute(sql, params).fetchall()
    return dict(r[0]) if r else None


out = {}

# A) EXPLAIN QUERY PLAN —— 热查询是否走索引
plans = {
    "asof_max_date": "SELECT MAX(trade_date) FROM daily_bar",
    "asof_count_by_date": "SELECT COUNT(*) FROM daily_bar WHERE trade_date='2026-09-29'",
    "asof_prev_date": "SELECT MAX(trade_date) FROM daily_bar WHERE trade_date<'2026-09-29'",
    "bars_by_sym_dv": "SELECT * FROM daily_bar WHERE symbol='688981' AND data_version='v1' ORDER BY trade_date",
    "bars_many_in": "SELECT * FROM daily_bar WHERE symbol IN ('688981','600519') AND data_version='v1'",
    "val_by_date": "SELECT COUNT(*) FROM daily_valuation WHERE trade_date='2026-09-27'",
    "ff_by_symbol": "SELECT * FROM fund_flow_daily WHERE symbol='688981'",
    "signal_by_ts": "SELECT * FROM signal WHERE ts>='2026-09-01' AND action IN ('buy','sell')",
    "news_asof": "SELECT * FROM news WHERE publish_time!='' AND REPLACE(publish_time,' ','T')<='2026-09-29T15:00:00'",
    "gap_check": "SELECT trade_date, COUNT(*) FROM daily_bar WHERE trade_date=(SELECT MAX(trade_date) FROM daily_bar WHERE trade_date<date('now','localtime'))",
    "lhb_by_date": "SELECT * FROM lhb_record WHERE trade_date='2026-09-29'",
    "fundamental_asof": "SELECT * FROM fundamental WHERE symbol='688981' AND data_version='v1' AND announce_date<='2026-09-29'",
    "instrument_industry": "SELECT symbol, industry FROM instrument WHERE industry IS NOT NULL AND industry != ''",
}
out["plans"] = {k: [dict(r) for r in q("EXPLAIN QUERY PLAN " + v)] for k, v in plans.items()}

# B) daily_bar 每日行数（近 40 个交易日）+ 覆盖
out["bars_per_day"] = q(
    "SELECT trade_date, COUNT(*) AS n, SUM(suspended) AS susp, "
    "SUM(CASE WHEN limit_up IS NULL THEN 1 ELSE 0 END) AS no_lu, "
    "SUM(CASE WHEN volume IS NULL OR volume<=0 THEN 1 ELSE 0 END) AS zero_vol "
    "FROM daily_bar GROUP BY trade_date ORDER BY trade_date DESC LIMIT 40")
out["bars_hist_span"] = one(
    "SELECT MIN(trade_date) mn, MAX(trade_date) mx, COUNT(DISTINCT trade_date) nd, "
    "COUNT(DISTINCT symbol) ns, COUNT(*) n FROM daily_bar")
out["bars_per_year"] = q(
    "SELECT substr(trade_date,1,4) y, COUNT(*) n, COUNT(DISTINCT trade_date) nd FROM daily_bar GROUP BY y ORDER BY y")

# C) source 分布 / suspended 与 volume 的一致性
out["source_dist"] = q(
    "SELECT source, COUNT(*) n, MIN(trade_date) mn, MAX(trade_date) mx FROM daily_bar GROUP BY source")
out["susp_consistency"] = q(
    "SELECT suspended, (volume IS NULL OR volume<=0) AS zero_vol, COUNT(*) n "
    "FROM daily_bar GROUP BY suspended, zero_vol")
out["zero_vol_open_eq_close"] = one(
    "SELECT COUNT(*) n FROM daily_bar WHERE (volume IS NULL OR volume<=0) AND open=close AND suspended=0")

# D) 每日股票数（用于发现缺口日）
out["thin_days"] = q(
    "SELECT trade_date, COUNT(*) n FROM daily_bar GROUP BY trade_date "
    "HAVING n < 3000 ORDER BY trade_date DESC LIMIT 30")
out["symbols_missing_recent"] = one(
    "SELECT COUNT(*) n FROM (SELECT symbol FROM daily_bar WHERE data_version='v1' "
    "GROUP BY symbol HAVING MAX(trade_date)<'2026-09-29')")

# E) daily_valuation 覆盖
out["val_per_day"] = q(
    "SELECT trade_date, COUNT(*) n, SUM(pe_ttm IS NOT NULL) pe, SUM(pb_mrq IS NOT NULL) pb, "
    "SUM(ps_ttm IS NOT NULL) ps, SUM(turnover_rate IS NOT NULL) tr, SUM(market_cap IS NOT NULL) mc "
    "FROM daily_valuation GROUP BY trade_date ORDER BY trade_date DESC LIMIT 15")
out["val_span"] = one(
    "SELECT MIN(trade_date) mn, MAX(trade_date) mx, COUNT(DISTINCT trade_date) nd, "
    "COUNT(DISTINCT symbol) ns FROM daily_valuation")
out["val_mc_no_turnover"] = one(
    "SELECT COUNT(DISTINCT symbol) n FROM daily_valuation WHERE market_cap IS NOT NULL "
    "AND symbol NOT IN (SELECT DISTINCT symbol FROM daily_valuation WHERE turnover_rate IS NOT NULL)")

# F) fund_flow_daily
out["ff_span"] = one(
    "SELECT MIN(trade_date) mn, MAX(trade_date) mx, COUNT(DISTINCT trade_date) nd, "
    "COUNT(DISTINCT symbol) ns, COUNT(*) n FROM fund_flow_daily")
out["ff_per_day"] = q(
    "SELECT trade_date, COUNT(*) n, SUM(main_net IS NOT NULL) mn, "
    "SUM(turnover_rate IS NOT NULL) tr, SUM(amount IS NOT NULL) am "
    "FROM fund_flow_daily GROUP BY trade_date ORDER BY trade_date DESC LIMIT 12")
out["ff_earliest"] = q(
    "SELECT trade_date, COUNT(*) n FROM fund_flow_daily GROUP BY trade_date ORDER BY trade_date LIMIT 8")
# 口径跳变：跨月均值（THS 总净额 vs 新浪 r0+r1）
out["ff_monthly"] = q(
    "SELECT substr(trade_date,1,7) m, COUNT(*) n, "
    "ROUND(AVG(main_net),1) avg_main, ROUND(AVG(ABS(main_net)),1) avg_abs_main, "
    "ROUND(AVG(super_large_net+large_net-main_net),1) avg_gap_sl_lg "
    "FROM fund_flow_daily GROUP BY m ORDER BY m")

# G) 情绪表
out["zt_span"] = one("SELECT MIN(trade_date) mn, MAX(trade_date) mx, COUNT(DISTINCT trade_date) nd, COUNT(*) n FROM limit_up_pool")
out["lhb_span"] = one("SELECT MIN(trade_date) mn, MAX(trade_date) mx, COUNT(DISTINCT trade_date) nd, COUNT(*) n FROM lhb_record")
out["commodity"] = q("SELECT symbol, COUNT(*) n, MIN(trade_date) mn, MAX(trade_date) mx FROM commodity_daily GROUP BY symbol")

# H) 事件表
out["events"] = {t: one(f"SELECT COUNT(*) n, MIN(rowid) a, MAX(rowid) b FROM {t}")
                 for t in ("forecast_event", "unlock_event", "reduce_event")}
out["forecast_dates"] = q("SELECT MIN(announce_date) mn, MAX(announce_date) mx, COUNT(DISTINCT symbol) ns FROM forecast_event")
out["unlock_dates"] = q("SELECT MIN(unlock_date) mn, MAX(unlock_date) mx, COUNT(DISTINCT symbol) ns FROM unlock_event")

# I) 格式一致性
out["alert_ts_formats"] = q(
    "SELECT kind, substr(ts,11,1) sep, COUNT(*) n, MIN(ts) mn, MAX(ts) mx FROM alert_log GROUP BY kind, sep")
out["snapshot_empty_ts"] = one("SELECT COUNT(*) n FROM realtime_snapshot WHERE ts='' OR ts IS NULL")
out["news_null_url"] = one("SELECT COUNT(*) n FROM news WHERE url IS NULL OR url=''")
out["news_pubtime_sep"] = q("SELECT substr(publish_time,11,1) sep, COUNT(*) n FROM news GROUP BY sep")
out["signal_dup"] = one(
    "SELECT COUNT(*) n FROM (SELECT cycle_id, symbol, COUNT(*) c FROM signal "
    "GROUP BY cycle_id, symbol HAVING c>1)")
out["rec_dup"] = one(
    "SELECT COUNT(*) n FROM (SELECT cycle_id, symbol, COUNT(*) c FROM recommendation "
    "GROUP BY cycle_id, symbol HAVING c>1)")
out["fundamental_null_report"] = one(
    "SELECT COUNT(*) n FROM fundamental WHERE report_date IS NULL")
out["instrument_null"] = one(
    "SELECT COUNT(*) n, SUM(list_date IS NULL) ld, SUM(delist_date IS NULL) dd, "
    "SUM(industry IS NULL OR industry='') noind, SUM(is_st) st, "
    "COUNT(DISTINCT status) nstatus FROM instrument")
out["instrument_status"] = q("SELECT status, COUNT(*) n FROM instrument GROUP BY status")
out["instrument_board"] = q("SELECT board, COUNT(*) n FROM instrument GROUP BY board ORDER BY n DESC LIMIT 15")

print(json.dumps(out, ensure_ascii=False, default=str, indent=1))
con.close()
