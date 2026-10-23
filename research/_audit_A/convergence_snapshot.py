# -*- coding: utf-8 -*-
"""收敛度快照：sina_raw vs 前复权源，按日期分段。"""
from __future__ import annotations

import json
import sqlite3
import sys

tag = sys.argv[1] if len(sys.argv) > 1 else "snapshot"
c = sqlite3.connect("file:E:/aiq-portable/data/aiq.db?mode=ro", uri=True, timeout=60)
c.row_factory = sqlite3.Row
out = {"tag": tag}
out["total"] = dict(c.execute(
    "SELECT COUNT(*) n, COUNT(DISTINCT symbol) ns FROM daily_bar WHERE data_version='v1'").fetchone())
out["by_source"] = [dict(r) for r in c.execute(
    "SELECT source, COUNT(*) n FROM daily_bar WHERE data_version='v1' "
    "GROUP BY source ORDER BY n DESC")]
# 目标段：2026-09-30 起（不复权接管区）
out["seg_after_0930"] = [dict(r) for r in c.execute(
    "SELECT source, COUNT(*) n, COUNT(DISTINCT symbol) ns FROM daily_bar "
    "WHERE data_version='v1' AND trade_date>='2026-09-30' GROUP BY source ORDER BY n DESC")]
# 全历史里 sina_raw 还剩多少（目标：逐步归零）
out["sina_raw_days"] = dict(c.execute(
    "SELECT COUNT(*) n, COUNT(DISTINCT symbol) ns, MIN(trade_date) mn, MAX(trade_date) mx "
    "FROM daily_bar WHERE data_version='v1' AND source='sina_raw'").fetchone())
print(json.dumps(out, ensure_ascii=False, indent=1))
c.close()
