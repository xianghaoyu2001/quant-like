# -*- coding: utf-8 -*-
"""只读探针 6：热查询耗时（证明全表扫的代价）。"""
from __future__ import annotations

import sqlite3
import time

DB = "E:/aiq-portable/data/aiq.db"
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=30)
cur = con.cursor()

CASES = [
    ("asof 末日计数 COUNT(*)=?", "SELECT COUNT(*) FROM daily_bar WHERE trade_date=?", ("2026-09-28",)),
    ("asof 末日 MAX(trade_date)", "SELECT MAX(trade_date) FROM daily_bar", ()),
    ("周期缺口兜底 MAX<", "SELECT MAX(trade_date) FROM daily_bar WHERE trade_date<?", ("2026-09-28",)),
    ("估值末日计数", "SELECT COUNT(*) FROM daily_valuation WHERE trade_date=?", ("2026-09-21",)),
    ("资金流全量(无过滤)", "SELECT COUNT(*) FROM fund_flow_daily", ()),
    ("资金流×日线 join 行数",
     "SELECT COUNT(*) FROM fund_flow_daily ff LEFT JOIN daily_bar b "
     "ON b.trade_date=ff.trade_date AND b.symbol=ff.symbol", ()),
    ("按股票查资金流(无索引)", "SELECT COUNT(*) FROM fund_flow_daily WHERE symbol='688981'", ()),
    ("signal 按 ts 过滤", "SELECT COUNT(*) FROM signal WHERE ts>='2026-09-01'", ()),
]
for name, sql, p in CASES:
    t0 = time.perf_counter()
    cur.execute(sql, p)
    r = cur.fetchall()
    dt = time.perf_counter() - t0
    print(f"{name:28s} {dt*1000:9.0f} ms   -> {r[0][0] if r else None}")
con.close()
