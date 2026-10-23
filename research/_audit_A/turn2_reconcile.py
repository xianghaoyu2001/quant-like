# -*- coding: utf-8 -*-
"""对齐 lead 的全库复核：解释 2,642（我，旧快照）vs 2,655（lead，当前快照）的差。

范围受限到 2026-09-25 起，只为确认"新增的 10 月行贡献了多少跳变"，
避免在重训负载下跑 7.7M 行的全表窗口函数。
"""
from __future__ import annotations

import json
import sqlite3

c = sqlite3.connect("file:E:/aiq-portable/data/aiq.db?mode=ro", uri=True, timeout=60)
c.row_factory = sqlite3.Row
cur = c.cursor()
out: dict = {}

out["rows_now"] = cur.execute("SELECT COUNT(*) FROM daily_bar").fetchone()[0]
out["max_date"] = cur.execute("SELECT MAX(trade_date) FROM daily_bar").fetchone()[0]
out["rows_2025plus"] = cur.execute(
    "SELECT COUNT(*) FROM daily_bar WHERE trade_date>='2025-01-01'").fetchone()[0]

# 尾部切片：2026-09-25 起（含新增的 10 月行）
cur.execute("CREATE TEMP TABLE w AS "
            "SELECT symbol, trade_date, close, source, "
            "  LAG(close)  OVER (PARTITION BY symbol ORDER BY trade_date) AS prev_close, "
            "  LAG(source) OVER (PARTITION BY symbol ORDER BY trade_date) AS prev_src "
            "FROM daily_bar WHERE trade_date>='2026-09-25'")
rows = [dict(r) for r in cur.execute(
    "SELECT trade_date, "
    " SUM(CASE WHEN prev_close>0 AND ABS(close/prev_close-1)>0.21 THEN 1 ELSE 0 END) jump21, "
    " SUM(CASE WHEN prev_close>0 AND ABS(close/prev_close-1)>0.21 "
    "          AND source<>prev_src THEN 1 ELSE 0 END) jump21_switch "
    "FROM w GROUP BY trade_date ORDER BY trade_date")]
out["tail_by_day"] = rows
out["tail_jump21"] = sum(r["jump21"] for r in rows)
out["tail_jump21_switch"] = sum(r["jump21_switch"] for r in rows)
print(json.dumps(out, ensure_ascii=False, indent=1))
c.close()
