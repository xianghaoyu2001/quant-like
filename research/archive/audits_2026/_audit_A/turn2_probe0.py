# -*- coding: utf-8 -*-
"""turn2 阶段0：只读核对当前生产库状态（与 A 报告基线对比）。"""
from __future__ import annotations

import json
import sqlite3

DB = "E:/aiq-portable/data/aiq.db"
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=20)
con.row_factory = sqlite3.Row
cur = con.cursor()


def q(sql, p=()):
    return [dict(r) for r in cur.execute(sql, p).fetchall()]


def one(sql, p=()):
    r = cur.execute(sql, p).fetchall()
    return dict(r[0]) if r else None


out = {}
# 表清单（新增 profile 相关？）
out["tables"] = [r["name"] for r in q(
    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
out["views"] = [r["name"] for r in q("SELECT name FROM sqlite_master WHERE type='view'")]

# 关键表新鲜度
for t, dcol in [("daily_bar", "trade_date"), ("daily_valuation", "trade_date"),
                ("fund_flow_daily", "trade_date"), ("limit_up_pool", "trade_date"),
                ("lhb_record", "trade_date"), ("fundamental", "announce_date"),
                ("signal", "ts"), ("prediction", "date"), ("cycle_log", "ts")]:
    try:
        out[f"{t}"] = one(f"SELECT COUNT(*) n, MIN({dcol}) mn, MAX({dcol}) mx FROM {t}")
    except Exception as e:  # noqa: BLE001
        out[f"{t}"] = f"ERR {e}"

# 停牌现状（本次主任务）
out["suspended_now"] = q("SELECT suspended, COUNT(*) n FROM daily_bar GROUP BY suspended")
out["susp_candidates"] = one(
    "SELECT COUNT(*) n, COUNT(DISTINCT symbol) ns FROM daily_bar "
    "WHERE (volume IS NULL OR volume<=0) AND open=close AND suspended=0")
out["susp_by_year"] = q(
    "SELECT substr(trade_date,1,4) y, COUNT(*) n FROM daily_bar "
    "WHERE (volume IS NULL OR volume<=0) AND open=close AND suspended=0 GROUP BY y ORDER BY y")
out["susp_by_month_recent"] = q(
    "SELECT substr(trade_date,1,7) m, COUNT(*) n FROM daily_bar "
    "WHERE (volume IS NULL OR volume<=0) AND open=close AND suspended=0 "
    "GROUP BY m ORDER BY m DESC LIMIT 12")
out["susp_already"] = one(
    "SELECT COUNT(*) n FROM daily_bar WHERE suspended=1")

# limit_up 缺失现状
out["limit_missing"] = one(
    "SELECT COUNT(*) n, SUM(limit_up IS NULL) lu, SUM(limit_down IS NULL) ld FROM daily_bar")
out["limit_missing_by_month"] = q(
    "SELECT substr(trade_date,1,7) m, COUNT(*) n, SUM(limit_up IS NULL) lu "
    "FROM daily_bar GROUP BY m ORDER BY m DESC LIMIT 9")

# data_version / profile 列
out["data_version"] = q("SELECT data_version, COUNT(*) n, MIN(trade_date) mn, MAX(trade_date) mx "
                        "FROM daily_bar GROUP BY data_version")
for t in ("signal", "recommendation", "prediction", "model_registry", "paper_account",
          "paper_position", "paper_equity", "paper_trade", "cycle_log"):
    try:
        cols = [r[1] for r in cur.execute(f"PRAGMA table_info({t})")]
        out[f"cols_{t}"] = cols
    except Exception as e:  # noqa: BLE001
        out[f"cols_{t}"] = f"ERR {e}"

# 最近 10 个交易日覆盖
out["bars_recent"] = q(
    "SELECT trade_date, COUNT(*) n, SUM(suspended) susp, SUM(limit_up IS NULL) nolu, "
    "SUM(volume IS NULL OR volume<=0) vol0 FROM daily_bar GROUP BY trade_date "
    "ORDER BY trade_date DESC LIMIT 10")

# instrument 概览（profile/board）
out["instrument"] = one(
    "SELECT COUNT(*) n, SUM(is_st) st, SUM(industry IS NULL OR industry='') noind, "
    "SUM(list_date IS NULL) nold, COUNT(DISTINCT status) nst FROM instrument")
out["instrument_board"] = q(
    "SELECT board, COUNT(*) n FROM instrument GROUP BY board ORDER BY n DESC")

# 北交所现存参考价档位（验证 P0-1 是否仍在）
out["bse_pricelimit"] = one(
    "SELECT COUNT(*) n, SUM(limit_up IS NOT NULL) lu FROM daily_bar "
    "WHERE symbol LIKE '920%'")

# 估值/资金流覆盖细节
out["val_recent"] = q(
    "SELECT trade_date, COUNT(*) n, SUM(pe_ttm IS NOT NULL) pe, SUM(pb_mrq IS NOT NULL) pb, "
    "SUM(ps_ttm IS NOT NULL) ps, SUM(turnover_rate IS NOT NULL) tr "
    "FROM daily_valuation GROUP BY trade_date ORDER BY trade_date DESC LIMIT 12")
out["ff_recent"] = q(
    "SELECT trade_date, COUNT(*) n, SUM(super_large_net IS NULL) sl_null, "
    "SUM(turnover_rate IS NOT NULL) tr FROM fund_flow_daily GROUP BY trade_date "
    "ORDER BY trade_date DESC LIMIT 8")
out["ff_span"] = one("SELECT COUNT(*) n, MIN(trade_date) mn, MAX(trade_date) mx FROM fund_flow_daily")

print(json.dumps(out, ensure_ascii=False, default=str, indent=1))
con.close()
