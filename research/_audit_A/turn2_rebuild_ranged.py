# -*- coding: utf-8 -*-
"""任务4 收口：区间受限（2025-01-01 起）测源切换跳变 + 两条 ±21% 守卫的实际拦截量。

区间受限是为了避开 7.7M 行全表窗口函数在写入负载下的饥饿（实测 >8 分钟）。
2025 年起覆盖 1,300 万行中的 ~130 万行、5534 只，足以给出比率并外推。
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

DB = "E:/aiq-portable/data/aiq.db"
OUT = Path(r"E:\ai-quant\research\_audit_A\turn2_rebuild_plan.json")
c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=60)
c.row_factory = sqlite3.Row
cur = c.cursor()
out: dict = {}
t0 = time.perf_counter()
cur.execute("CREATE TEMP TABLE w AS "
            "SELECT symbol, trade_date, open, close, source, "
            "  LAG(close)  OVER (PARTITION BY symbol ORDER BY trade_date) AS prev_close, "
            "  LAG(source) OVER (PARTITION BY symbol ORDER BY trade_date) AS prev_src "
            "FROM daily_bar WHERE trade_date>='2025-01-01'")
out["scope"] = "trade_date >= 2025-01-01"
out["t_build_s"] = round(time.perf_counter() - t0, 1)


def one(sql, p=()):
    r = cur.execute(sql, p).fetchall()
    return dict(r[0]) if r else {}


out["rows"] = one("SELECT COUNT(*) n FROM w")["n"]
out["switches"] = one("SELECT COUNT(*) n FROM w WHERE prev_src IS NOT NULL "
                      "AND source<>prev_src AND prev_close>0")["n"]
out["jump_gt21"] = one("SELECT COUNT(*) n FROM w WHERE prev_close>0 "
                       "AND ABS(close/prev_close-1)>0.21")["n"]
out["jump_gt21_at_switch"] = one(
    "SELECT COUNT(*) n FROM w WHERE prev_close>0 AND source<>prev_src "
    "AND ABS(close/prev_close-1)>0.21")["n"]
out["gap_guard"] = one("SELECT COUNT(*) n FROM w WHERE prev_close>0 AND open>0 "
                       "AND ABS(open/prev_close-1)>0.21")["n"]
out["gap_guard_at_switch"] = one(
    "SELECT COUNT(*) n FROM w WHERE prev_close>0 AND open>0 AND source<>prev_src "
    "AND ABS(open/prev_close-1)>0.21")["n"]
out["symbols"] = one("SELECT COUNT(DISTINCT symbol) n FROM w")["n"]
rows = cur.execute("SELECT ABS(close/prev_close-1) v FROM w WHERE prev_src IS NOT NULL "
                   "AND source<>prev_src AND prev_close>0 ORDER BY v").fetchall()
vals = [r["v"] for r in rows]
if vals:
    def pct(p):
        return round(vals[min(len(vals) - 1, int(len(vals) * p))], 5)
    out["switch_jump_pct"] = {"n": len(vals), "p50": pct(.5), "p90": pct(.9),
                              "p99": pct(.99), "p999": pct(.999),
                              "max": round(vals[-1], 3),
                              "gt21": sum(1 for v in vals if v > 0.21),
                              "gt5": sum(1 for v in vals if v > 0.05)}
# 外推：全库（2020-01 起）与 2025 起的行数比
out["extrapolation"] = {
    "note": "全库 2,642 个 >21% 日跳变（A 审计实测），其中 1,753 在源切换点；"
            "本区间只取 2025 起，比率用于交叉验证，不外推绝对值",
}
OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
c.close()
