# -*- coding: utf-8 -*-
"""收口统计：四项修复的 before/after 数字。"""
from __future__ import annotations

import json
import sqlite3

c = sqlite3.connect("file:E:/aiq-portable/data/aiq.db?mode=ro", uri=True)
c.row_factory = sqlite3.Row


def one(sql, p=()):
    r = c.execute(sql, p).fetchall()
    return dict(r[0]) if r else None


out = {}
out["suspended"] = [dict(r) for r in c.execute(
    "SELECT suspended, COUNT(*) n FROM daily_bar GROUP BY suspended")]
out["limit_null"] = one(
    "SELECT COUNT(*) n, SUM(limit_up IS NULL) lu, SUM(limit_down IS NULL) ld FROM daily_bar")
out["bse_limit_ratio"] = one(
    "SELECT COUNT(*) n, SUM(limit_up IS NOT NULL) lu FROM daily_bar WHERE symbol LIKE '920%'")
out["bse_null_now"] = one(
    "SELECT COUNT(*) n, SUM(limit_up IS NULL) lu FROM daily_bar WHERE symbol LIKE '920%'")
out["valuation"] = one(
    "SELECT MAX(trade_date) mx, COUNT(*) n, SUM(pe_ttm IS NOT NULL) pe, "
    "SUM(ps_ttm IS NOT NULL) ps, SUM(turnover_rate IS NOT NULL) tr FROM daily_valuation")
out["valuation_recent"] = [dict(r) for r in c.execute(
    "SELECT trade_date, COUNT(*) n, SUM(pe_ttm IS NOT NULL) pe, SUM(ps_ttm IS NOT NULL) ps "
    "FROM daily_valuation WHERE trade_date>='2026-10-20' GROUP BY trade_date")]
out["ff"] = one(
    "SELECT MAX(trade_date) mx, COUNT(*) n, SUM(super_large_net IS NOT NULL) sl FROM fund_flow_daily")
out["ff_since_0914"] = [dict(r) for r in c.execute(
    "SELECT trade_date, COUNT(*) n, SUM(super_large_net IS NOT NULL) sl, "
    "SUM(turnover_rate IS NOT NULL) tr FROM fund_flow_daily "
    "WHERE trade_date>='2026-09-11' GROUP BY trade_date ORDER BY trade_date")]
out["bak_tables"] = [r[0] for r in c.execute(
    "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'daily_bar_bak_%'")]
out["bak_rows"] = {t: c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                   for t in out["bak_tables"]}
print(json.dumps(out, ensure_ascii=False, default=str, indent=1))
c.close()
