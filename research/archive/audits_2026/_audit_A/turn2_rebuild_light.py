# -*- coding: utf-8 -*-
"""轻量版任务4取证：
A) 源切换统计 + ±21% 两条守卫实际会砍掉多少样本（窗口函数，一次扫描）
B) baostock 覆盖率：只查最近 5 天（覆盖性判定不需要 5 年），测覆盖只数 + 单只耗时
"""
from __future__ import annotations

import json
import random
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DB = "E:/aiq-portable/data/aiq.db"
OUT = Path(r"E:\ai-quant\research\_audit_A\turn2_rebuild_plan.json")
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=60)
con.row_factory = sqlite3.Row
c = con.cursor()
out: dict = {}

t0 = time.perf_counter()
con.execute("CREATE TEMP TABLE w AS "
            "SELECT symbol, trade_date, open, close, source, "
            "  LAG(close)  OVER (PARTITION BY symbol ORDER BY trade_date) AS prev_close, "
            "  LAG(source) OVER (PARTITION BY symbol ORDER BY trade_date) AS prev_src "
            "FROM daily_bar")
out["t_build_s"] = round(time.perf_counter() - t0, 1)

def one(sql, p=()):
    return dict(c.execute(sql, p).fetchone())

out["rows"] = one("SELECT COUNT(*) n FROM w")["n"]
out["switches"] = one(
    "SELECT COUNT(*) n FROM w WHERE prev_src IS NOT NULL AND source<>prev_src")["n"]
out["switch_with_jump_gt21"] = one(
    "SELECT COUNT(*) n FROM w WHERE prev_src IS NOT NULL AND source<>prev_src "
    "AND prev_close>0 AND ABS(close/prev_close-1)>0.21")["n"]
out["jump_gt21_all"] = one(
    "SELECT COUNT(*) n FROM w WHERE prev_close>0 AND ABS(close/prev_close-1)>0.21")["n"]
out["jump_gt5_all"] = one(
    "SELECT COUNT(*) n FROM w WHERE prev_close>0 AND ABS(close/prev_close-1)>0.05")["n"]
# 守卫1（入场日跳空 |open/prev_close-1| > 21%）会砍掉的行数
out["gap_guard_dropped"] = one(
    "SELECT COUNT(*) n FROM w WHERE prev_close>0 AND open>0 "
    "AND ABS(open/prev_close-1)>0.21")["n"]
out["gap_guard_dropped_at_switch"] = one(
    "SELECT COUNT(*) n FROM w WHERE prev_close>0 AND open>0 "
    "AND ABS(open/prev_close-1)>0.21 AND prev_src IS NOT NULL AND source<>prev_src")["n"]
# 守卫3（持有窗口内 |日收益|>21%）影响：每个跳变污染其前 h 个标签
out["h"] = 20
out["hold_guard_labels_est"] = out["jump_gt21_all"] * 20
# 切换处 |跳变| 分位
vals = [r["v"] for r in c.execute(
    "SELECT ABS(close/prev_close-1) v FROM w WHERE prev_src IS NOT NULL AND source<>prev_src "
    "AND prev_close>0 AND v IS NOT NULL ORDER BY v")] if False else []
rows = c.execute("SELECT ABS(close/prev_close-1) v FROM w WHERE prev_src IS NOT NULL "
                 "AND source<>prev_src AND prev_close>0 ORDER BY v").fetchall()
vals = [r["v"] for r in rows]
if vals:
    def pct(p):
        return round(vals[min(len(vals) - 1, int(len(vals) * p))], 5)
    out["switch_jump_pct"] = {"n": len(vals), "p50": pct(.5), "p90": pct(.9),
                              "p99": pct(.99), "p999": pct(.999), "max": round(vals[-1], 3),
                              "gt21": sum(1 for v in vals if v > 0.21)}

# ---------------------------------------------------- B) baostock 覆盖率
import baostock as bs  # noqa: E402

lg = bs.login()
out["bs_login"] = f"{lg.error_code} {lg.error_msg}"
syms = [r["symbol"] for r in c.execute("SELECT symbol FROM instrument ORDER BY symbol")]
by_board: dict[str, list[str]] = {}
for s in syms:
    by_board.setdefault(s[:3], []).append(s)
rng = random.Random(7)
sample: list[str] = []
for b, lst in sorted(by_board.items()):
    sample.extend(rng.sample(lst, min(25, len(lst))))
t1 = time.perf_counter()
ok = 0
bad: list[str] = []
per: list[float] = []
rows_n = 0
try:
    for s in sample:
        if s.startswith(("4", "8", "920")):
            bad.append(s)
            continue
        code = ("sh." if s.startswith("6") else "sz.") + s
        tt = time.perf_counter()
        rs = bs.query_history_k_data_plus(code, "date,close", start_date="2026-10-15",
                                          end_date="2026-10-22", frequency="d", adjustflag="2")
        n = 0
        while rs.error_code == "0" and rs.next():
            n += 1
        per.append(time.perf_counter() - tt)
        if n:
            ok += 1
            rows_n += n
        else:
            bad.append(s)
finally:
    bs.logout()
el = time.perf_counter() - t1
out["bs_coverage"] = {
    "sample": len(sample), "with_data": ok, "unsupported_or_empty": bad,
    "rows": rows_n, "elapsed_s": round(el, 1),
    "sec_per_symbol_mean": round(sum(per) / len(per), 3) if per else None,
}
n_shsz = len([s for s in syms if not s.startswith(("4", "8", "920"))])
out["bs_projection"] = {
    "sh_sz_symbols": n_shsz,
    "est_5y_min_sequential": round(n_shsz * 0.6 / 60, 1),
    "note": "5 年窗口 = 1300 行，baostock 逐行 TCP 取数实测 ~3ms/行 → 单只 ~4s，"
            "必须多进程（6 进程 ≈ {} 分钟）".format(round(n_shsz * 4 / 6 / 60, 1)),
}
OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
con.close()
