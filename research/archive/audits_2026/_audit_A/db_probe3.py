# -*- coding: utf-8 -*-
"""只读审计探针 3：源混写 / 涨跌停档位 / 口径跳变 / 僵尸表。"""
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

# 1) 字符串比较验证（check_data_gap 去重）
out["str_cmp"] = one("SELECT ('2026-09-29 12:00:00' >= '2026-09-29T00:00:00') AS space_ge_T, "
                     "('2026-09-29T12:00:00' >= '2026-09-29T00:00:00') AS T_ge_T")

# 2) 多源混写：同 symbol 混多个 source
out["mixed_src_syms"] = one(
    "SELECT COUNT(*) n FROM (SELECT symbol FROM daily_bar GROUP BY symbol "
    "HAVING COUNT(DISTINCT source)>1)")
out["mixed_detail"] = q(
    "SELECT combo, COUNT(*) syms FROM ("
    "  SELECT symbol, group_concat(DISTINCT source) combo FROM daily_bar GROUP BY symbol) "
    "GROUP BY combo ORDER BY syms DESC LIMIT 12")
# sina_raw（不复权）与 前复权 共存符号数
out["sina_raw_overlap"] = one(
    "SELECT COUNT(DISTINCT a.symbol) n FROM daily_bar a JOIN daily_bar b "
    "ON a.symbol=b.symbol AND a.trade_date=b.trade_date "
    "WHERE a.source='sina_raw' AND b.source<>'sina_raw'")

# 3) 涨跌停档位实测：limit_up/prev_close-1 的众数（按板块，窗口函数算昨收）
out["limit_ratio_by_board"] = q("""
WITH x AS (
  SELECT substr(symbol,1,3) b,
         limit_up / (LAG(close) OVER (PARTITION BY symbol ORDER BY trade_date)) - 1 AS r
  FROM daily_bar WHERE limit_up IS NOT NULL
)
SELECT b, COUNT(*) n, ROUND(AVG(r),4) avg_r,
       ROUND(MIN(r),4) mn, ROUND(MAX(r),4) mx,
       SUM(CASE WHEN r>0.28 THEN 1 ELSE 0 END) n30,
       SUM(CASE WHEN r>0.18 AND r<=0.25 THEN 1 ELSE 0 END) n20,
       SUM(CASE WHEN r>0.08 AND r<=0.12 THEN 1 ELSE 0 END) n10,
       SUM(CASE WHEN r>0.03 AND r<=0.07 THEN 1 ELSE 0 END) n5
FROM x WHERE r IS NOT NULL GROUP BY b ORDER BY n DESC LIMIT 16""")

# 4) 北交所/920 是否有日线
out["bse_bars"] = q("SELECT substr(symbol,1,3) b, COUNT(*) n, COUNT(DISTINCT symbol) ns, "
                    "MIN(trade_date) mn, MAX(trade_date) mx FROM daily_bar "
                    "WHERE symbol LIKE '920%' OR symbol LIKE '8%' OR symbol LIKE '4%' GROUP BY b")

# 5) fund_flow 口径切换：super_large_net 非空 vs turnover 非空
out["ff_regime"] = q(
    "SELECT substr(trade_date,1,7) m, COUNT(*) n, "
    "SUM(super_large_net IS NOT NULL) sl, SUM(turnover_rate IS NOT NULL) tr, "
    "ROUND(AVG(ABS(main_net)),0) abs_main "
    "FROM fund_flow_daily WHERE trade_date>='2026-08-01' GROUP BY m")
out["ff_daily_switch"] = q(
    "SELECT trade_date, COUNT(*) n, SUM(super_large_net IS NULL) sl_null, "
    "SUM(turnover_rate IS NOT NULL) tr_nn, ROUND(AVG(ABS(main_net)),0) abs_main "
    "FROM fund_flow_daily WHERE trade_date>='2026-09-01' GROUP BY trade_date ORDER BY trade_date")

# 6) 估值：真正有 turnover/market_cap 的日期集合
out["val_tr_dates"] = q(
    "SELECT COUNT(DISTINCT trade_date) n, MIN(trade_date) mn, MAX(trade_date) mx "
    "FROM daily_valuation WHERE turnover_rate IS NOT NULL")
out["val_ps_nonnull"] = one("SELECT COUNT(*) n FROM daily_valuation WHERE ps_ttm IS NOT NULL")
# 非交易日行
out["val_phantom"] = q(
    "SELECT v.trade_date, COUNT(*) n FROM daily_valuation v "
    "WHERE v.trade_date NOT IN (SELECT DISTINCT trade_date FROM daily_bar) "
    "GROUP BY v.trade_date ORDER BY v.trade_date DESC LIMIT 25")
out["val_phantom_total"] = one(
    "SELECT COUNT(DISTINCT trade_date) nd, COUNT(*) n FROM daily_valuation "
    "WHERE trade_date NOT IN (SELECT DISTINCT trade_date FROM daily_bar)")

# 7) 僵尸表
out["fundamental_old"] = one(
    "SELECT COUNT(*) n, MIN(announce_date) mn, MAX(announce_date) mx, "
    "COUNT(DISTINCT symbol) ns FROM fundamental_old")
out["fundamental_new"] = one(
    "SELECT COUNT(*) n, MIN(announce_date) mn, MAX(announce_date) mx, "
    "COUNT(DISTINCT symbol) ns FROM fundamental")
out["fund_old_overlap"] = one(
    "SELECT COUNT(DISTINCT o.symbol) n FROM fundamental_old o")
out["fund_both"] = one(
    "SELECT COUNT(DISTINCT n.symbol) n FROM fundamental n WHERE n.symbol IN "
    "(SELECT symbol FROM fundamental_old)")

# 8) signal / cycle_log 概览
out["signal_span"] = one("SELECT COUNT(*) n, MIN(ts) mn, MAX(ts) mx, "
                         "COUNT(DISTINCT cycle_id) nc FROM signal")
out["signal_actions"] = q("SELECT action, COUNT(*) n FROM signal GROUP BY action ORDER BY n DESC")
out["cycle_status"] = q("SELECT status, COUNT(*) n, MIN(ts) mn, MAX(ts) mx FROM cycle_log GROUP BY status")
out["recent_cycles"] = q("SELECT cycle_id, ts, n_universe, n_recs, status FROM cycle_log "
                         "ORDER BY ts DESC LIMIT 10")
out["rec_span"] = one("SELECT COUNT(*) n, MIN(ts) mn, MAX(ts) mx FROM recommendation")
out["pred_span"] = one("SELECT COUNT(*) n, MIN(date) mn, MAX(date) mx, "
                       "COUNT(DISTINCT model_version) nm FROM prediction")
out["snapshot_span"] = one("SELECT COUNT(*) n, MIN(ts) mn, MAX(ts) mx, "
                           "COUNT(DISTINCT substr(ts,1,10)) nd FROM realtime_snapshot")
out["paper"] = {"pos": q("SELECT symbol, qty, avg_cost, last_price, buy_date FROM paper_position"),
                "acct": one("SELECT * FROM paper_account")}
out["model_registry"] = q("SELECT model_version, kind, trained_at, train_end_date, status, regime "
                          "FROM model_registry ORDER BY trained_at DESC LIMIT 12")
out["model_count"] = q("SELECT kind, COUNT(*) n FROM model_registry GROUP BY kind")

# 9) is_st 覆盖 vs ST 名称
out["st_mismatch"] = one(
    "SELECT SUM(CASE WHEN name LIKE '%ST%' AND is_st=0 THEN 1 ELSE 0 END) name_st_flag_not_set, "
    "SUM(CASE WHEN name NOT LIKE '%ST%' AND is_st=1 THEN 1 ELSE 0 END) flag_set_name_not, "
    "SUM(CASE WHEN name LIKE '%退%' THEN 1 ELSE 0 END) tui FROM instrument")

# 10) 每日 920 板块的涨跌停参考价缺失
out["bse_limits"] = one(
    "SELECT COUNT(*) n, SUM(limit_up IS NULL) null_lu FROM daily_bar WHERE symbol LIKE '920%'")

# 11) news / sentiment / verdict 最新
out["news_span"] = one("SELECT COUNT(*) n, MIN(publish_time) mn, MAX(publish_time) mx FROM news")
out["verdict_span"] = one("SELECT COUNT(*) n, MIN(ts) mn, MAX(ts) mx FROM agent_verdict")
out["llm_cost"] = q("SELECT * FROM llm_cost_daily ORDER BY date DESC LIMIT 8")
out["app_state"] = q("SELECT * FROM app_state")

print(json.dumps(out, ensure_ascii=False, default=str, indent=1))
con.close()
