# -*- coding: utf-8 -*-
"""只读探针 5：并发写入取证（审计期间生产库是否被改）。"""
from __future__ import annotations

import json
import os
import sqlite3
import time

DB = "E:/aiq-portable/data/aiq.db"
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=20)
con.row_factory = sqlite3.Row
cur = con.cursor()


def q(sql, params=()):
    return [dict(r) for r in cur.execute(sql, params).fetchall()]


out = {}
out["now"] = time.strftime("%Y-%m-%dT%H:%M:%S")
out["files"] = {n: {"mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(os.path.getmtime(os.path.join(os.path.dirname(DB), n)))),
                    "size": os.path.getsize(os.path.join(os.path.dirname(DB), n))}
                for n in os.listdir(os.path.dirname(DB)) if n.startswith("aiq.db")}
out["total_bars"] = q("SELECT COUNT(*) n FROM daily_bar")
out["max_date"] = q("SELECT trade_date, COUNT(*) n, MIN(source) mn_src, MAX(source) mx_src, "
                    "group_concat(DISTINCT source) srcs, group_concat(DISTINCT data_version) dvs "
                    "FROM daily_bar WHERE trade_date>='2026-09-30' GROUP BY trade_date "
                    "ORDER BY trade_date")
out["oct_syms"] = q("SELECT symbol, COUNT(*) n, MIN(trade_date) mn, MAX(trade_date) mx, "
                    "MIN(source) src, MIN(data_version) dv FROM daily_bar "
                    "WHERE trade_date>='2026-10-01' GROUP BY symbol ORDER BY n DESC LIMIT 15")
out["oct_board"] = q("SELECT substr(symbol,1,3) b, COUNT(*) n, COUNT(DISTINCT symbol) ns "
                     "FROM daily_bar WHERE trade_date>='2026-10-01' GROUP BY b ORDER BY n DESC")
out["other_tables_now"] = q(
    "SELECT 'cycle_log' t, COUNT(*) n, MAX(ts) mx FROM cycle_log "
    "UNION ALL SELECT 'signal', COUNT(*), MAX(ts) FROM signal "
    "UNION ALL SELECT 'snapshot', COUNT(*), MAX(ts) FROM realtime_snapshot "
    "UNION ALL SELECT 'paper_trade', COUNT(*), MAX(ts) FROM paper_trade")
print(json.dumps(out, ensure_ascii=False, default=str, indent=1))
con.close()
