# -*- coding: utf-8 -*-
"""资金流统一口径回填的收口验证。"""
from __future__ import annotations

import json
import sqlite3

c = sqlite3.connect("file:E:/aiq-portable/data/aiq.db?mode=ro", uri=True, timeout=60)
c.row_factory = sqlite3.Row
out = {}
out["span"] = dict(c.execute(
    "SELECT MIN(trade_date) mn, MAX(trade_date) mx, COUNT(*) n FROM fund_flow_daily").fetchone())
out["days"] = [dict(r) for r in c.execute(
    "SELECT trade_date, COUNT(*) n, SUM(super_large_net IS NOT NULL) sl, "
    "SUM(turnover_rate IS NOT NULL) tr, SUM(amount IS NOT NULL) amt "
    "FROM fund_flow_daily WHERE trade_date>='2026-09-11' GROUP BY trade_date "
    "ORDER BY trade_date")]
out["pre_switch"] = dict(c.execute(
    "SELECT COUNT(*) n, SUM(super_large_net IS NOT NULL) sl FROM fund_flow_daily "
    "WHERE trade_date<'2026-09-14'").fetchone())
out["post_switch"] = dict(c.execute(
    "SELECT COUNT(*) n, SUM(super_large_net IS NOT NULL) sl, "
    "SUM(turnover_rate IS NOT NULL) tr FROM fund_flow_daily "
    "WHERE trade_date>='2026-09-14'").fetchone())
# 断供检查：日线交易日 vs 资金流覆盖
out["gap"] = [dict(r) for r in c.execute(
    "SELECT b.trade_date, COUNT(f.symbol) n FROM (SELECT DISTINCT trade_date FROM daily_bar "
    "WHERE trade_date>='2026-09-25') b LEFT JOIN (SELECT DISTINCT trade_date, symbol "
    "FROM fund_flow_daily) f ON f.trade_date=b.trade_date GROUP BY b.trade_date "
    "ORDER BY b.trade_date")]
print(json.dumps(out, ensure_ascii=False, indent=1))
c.close()
