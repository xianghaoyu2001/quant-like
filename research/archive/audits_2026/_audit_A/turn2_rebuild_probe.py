# -*- coding: utf-8 -*-
"""任务4：复权基混写的量化 + baostock 前复权全量重建可行性实测。

A) 库内：源切换边界数量、切换处 |日收益| 分位、±21% 标签守卫能挡掉多少
B) baostock：抽样实测覆盖率/耗时/行数 → 外推全市场重建成本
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

con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=30)
con.row_factory = sqlite3.Row
c = con.cursor()
out: dict = {}

# ---------------------------------------------------------------- A) 库内量化
con.execute("CREATE TEMP TABLE ret AS SELECT symbol, trade_date, close, source, "
            "  close/LAG(close) OVER (PARTITION BY symbol ORDER BY trade_date)-1 AS r, "
            "  LAG(source) OVER (PARTITION BY symbol ORDER BY trade_date) AS prev_src "
            "FROM daily_bar")
out["switch_total"] = c.execute(
    "SELECT COUNT(*) FROM ret WHERE prev_src IS NOT NULL AND source<>prev_src").fetchone()[0]
out["rows_total"] = c.execute("SELECT COUNT(*) FROM ret WHERE r IS NOT NULL").fetchone()[0]
for lo, hi, label in ((0, 0.5, "le5"), (0.5, 1.1, "5to11"), (1.1, 2.1, "11to21"),
                      (2.1, 5.0, "21to50"), (5.0, 1e9, "gt50")):
    n = c.execute("SELECT COUNT(*) FROM ret WHERE prev_src IS NOT NULL AND source<>prev_src "
                  "AND ABS(r)>? AND ABS(r)<=?", (lo / 100, hi / 100)).fetchone()[0]
    tot = c.execute("SELECT COUNT(*) FROM ret WHERE ABS(r)>? AND ABS(r)<=?",
                    (lo / 100, hi / 100)).fetchone()[0]
    out[f"switch_ret_{label}"] = {"at_switch": n, "all_rows": tot}
# 切换处跳变幅度分位
q = c.execute("SELECT ABS(r) v FROM ret WHERE prev_src IS NOT NULL AND source<>prev_src "
              "AND r IS NOT NULL ORDER BY v").fetchall()
vals = [r["v"] for r in q]
if vals:
    def pct(p):
        return round(vals[min(len(vals) - 1, int(len(vals) * p))], 5)
    out["switch_abs_ret_pct"] = {"p50": pct(.5), "p90": pct(.9), "p99": pct(.99),
                                 "p999": pct(.999), "max": round(vals[-1], 4), "n": len(vals)}

# ±21% 守卫的实际效力：两种守卫各自会砍掉多少标签
#   守卫1：入场 gap = open[p+1]/close[p]-1，|gap|>21%
#   守卫3：持有窗口 (p+1, p+1+h] 内存在 |日收益|>21%（h=20）
out["guard_impact"] = []
for h in (20,):
    row = c.execute(
        "WITH d AS (SELECT symbol, trade_date, close, open, "
        "  LAG(close) OVER (PARTITION BY symbol ORDER BY trade_date) AS prev FROM daily_bar) "
        "SELECT COUNT(*) AS n_samples, "
        " SUM(CASE WHEN prev IS NOT NULL AND open>0 AND ABS(open/prev-1)>0.21 THEN 1 ELSE 0 END) AS gap_dropped "
        "FROM d WHERE prev IS NOT NULL").fetchone()
    out["guard_impact"].append({"h": h, "rows": row["n_samples"],
                                "gap_guard_dropped": row["gap_dropped"]})
# 含跳变的"标签"数估算：每个 >21% 跳变会污染其前 h 个标签
out["jump_events"] = c.execute("SELECT COUNT(*) FROM ret WHERE ABS(r)>0.21").fetchone()[0]
out["jump_events_at_switch"] = c.execute(
    "SELECT COUNT(*) FROM ret WHERE ABS(r)>0.21 AND source<>prev_src").fetchone()[0]
# 受污染的特征行：跳变后 N 天内所有"跨切换窗口"的回看特征失真
out["corrupt_feature_rows_est"] = {
    "lookback_1": out["jump_events"],
    "lookback_20": out["jump_events"] * 20,
    "lookback_250": out["jump_events"] * 250,
}

# ---------------------------------------------------- B) baostock 覆盖率实测
import baostock as bs  # noqa: E402

lg = bs.login()
out["bs_login"] = f"{lg.error_code} {lg.error_msg}"
syms = [r["symbol"] for r in c.execute("SELECT symbol FROM instrument ORDER BY symbol")]
rng = random.Random(42)
by_board: dict[str, list[str]] = {}
for s in syms:
    by_board.setdefault(s[:3], []).append(s)
sample: list[str] = []
for b, lst in sorted(by_board.items()):
    sample.extend(rng.sample(lst, min(12, len(lst))))
out["sample_by_board"] = {b: len(lst) for b, lst in sorted(by_board.items())}
out["sample_n"] = len(sample)

START, END = "2021-07-01", "2026-10-22"
t0 = time.perf_counter()
ok = 0
rows_total = 0
per_sym = []
bad: list[str] = []
try:
    for s in sample:
        code = ("sh." if s.startswith("6") else "sz.") + s
        if s.startswith(("4", "8", "920")):
            bad.append(s)
            continue
        t1 = time.perf_counter()
        rs = bs.query_history_k_data_plus(code, "date,close", start_date=START,
                                          end_date=END, frequency="d", adjustflag="2")
        n = 0
        while rs.error_code == "0" and rs.next():
            n += 1
        dt = time.perf_counter() - t1
        per_sym.append(dt)
        if n:
            ok += 1
            rows_total += n
        else:
            bad.append(s)
finally:
    bs.logout()
elapsed = time.perf_counter() - t0
out["bs_probe"] = {
    "sample": len(sample), "with_data": ok, "empty_or_unsupported": bad[:20],
    "rows_fetched": rows_total, "elapsed_s": round(elapsed, 1),
    "sec_per_symbol_median": round(sorted(per_sym)[len(per_sym) // 2], 3) if per_sym else None,
    "sec_per_symbol_mean": round(sum(per_sym) / len(per_sym), 3) if per_sym else None,
}
n_all = len([s for s in syms if not s.startswith(("4", "8", "920"))])
med = out["bs_probe"]["sec_per_symbol_mean"] or 0.4
out["projection"] = {
    "sh_sz_symbols": n_all,
    "est_sequential_min": round(n_all * med / 60, 1),
    "est_6proc_min": round(n_all * med / 6 / 60, 1),
    "est_rows": n_all * (rows_total // max(1, ok)) if ok else None,
    "est_upsert_min_at_50k_rows_s": round(
        (n_all * (rows_total // max(1, ok)) / 50000) / 60, 1) if ok else None,
}
OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
con.close()
