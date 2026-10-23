# -*- coding: utf-8 -*-
"""计时：fetch_valuation 的缺口探测 SQL（找出 hang 点）。"""
from __future__ import annotations

import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DB = "E:/aiq-portable/data/aiq.db"
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=30)
con.row_factory = sqlite3.Row
c = con.cursor()

CASES = [
    ("MAX(trade_date) FROM daily_bar",
     "SELECT MAX(trade_date) AS mx FROM daily_bar", ()),
    ("MAX FROM daily_valuation pe NOT NULL",
     "SELECT MAX(trade_date) AS mx FROM daily_valuation WHERE data_version=? AND pe_ttm IS NOT NULL",
     ("v1",)),
    ("MAX 且 IN 子查询（旧实现）",
     "SELECT MAX(trade_date) AS mx FROM daily_valuation WHERE data_version=? "
     "AND pe_ttm IS NOT NULL AND trade_date IN (SELECT trade_date FROM daily_bar)", ("v1",)),
    ("最近交易日 <= ?",
     "SELECT MAX(trade_date) AS d FROM daily_bar WHERE trade_date<=?", ("2026-09-27",)),
    ("窗口交易日列表",
     "SELECT DISTINCT trade_date FROM daily_bar WHERE trade_date>=? AND trade_date<=? "
     "ORDER BY trade_date", ("2026-09-24", "2026-10-22")),
    ("instrument active",
     "SELECT symbol FROM instrument WHERE status='active' ORDER BY symbol", ()),
]
for name, sql, params in CASES:
    t0 = time.perf_counter()
    rows = c.execute(sql, params).fetchall()
    dt = time.perf_counter() - t0
    print(f"{name:36s} {dt*1000:9.0f} ms  rows={len(rows)}  first={dict(rows[0]) if rows else None}")
con.close()
