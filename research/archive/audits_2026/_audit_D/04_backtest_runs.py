# -*- coding: utf-8 -*-
"""D 审计：backtest_run 30 条记录 + 生产日志漏斗打点。"""
import sqlite3
import json
import numpy as np
from collections import Counter, defaultdict

DB = "file:E:/aiq-portable/data/aiq.db?mode=ro"


def conn():
    c = sqlite3.connect(DB, uri=True, timeout=60)
    c.row_factory = sqlite3.Row
    return c


def sec(t):
    print("\n" + "=" * 78 + "\n== " + t + "\n" + "=" * 78)


def main():
    c = conn()
    sec("backtest_run 30 条")
    rows = c.execute("SELECT * FROM backtest_run ORDER BY start, run_id").fetchall()
    print("%-22s %-10s %-10s %-6s %2s %8s %8s %8s %8s %s" % (
        "run_id", "start", "end", "status", "n", "ret", "sharpe", "dd", "excess", "feature_ver"))
    for r in rows:
        try:
            m = json.loads(r["metrics_json"] or "{}")
        except Exception:
            m = {}
        nt = c.execute("SELECT COUNT(*) FROM backtest_trade WHERE run_id=?",
                       (r["run_id"],)).fetchone()[0]
        print("%-22s %-10s %-10s %-6s %2d %8.4f %8.3f %8.4f %8s %s" % (
            r["run_id"][:22], (r["start"] or "")[:10], (r["end"] or "")[:10],
            (r["status"] or "")[:6], nt,
            m.get("total_return", float("nan")), m.get("sharpe", float("nan")),
            m.get("max_drawdown", float("nan")),
            ("%.4f" % m["excess_return"]) if "excess_return" in m else "-",
            r["feature_version"]))
    print("\nmetrics 键集合:", sorted({k for r in rows for k in json.loads(r["metrics_json"] or "{}")}))
    # 曲线长度/笔数
    print("\n-- 曲线长度 vs 日历天数（annual_return 口径校验）--")
    for r in rows[-6:]:
        try:
            cv = json.loads(r["curve_json"] or "{}")
            dates, eq = cv.get("dates", []), cv.get("equity", [])
            m = json.loads(r["metrics_json"] or "{}")
            if len(dates) >= 2:
                days = (np.datetime64(dates[-1][:10]) - np.datetime64(dates[0][:10])).astype(int)
                print("  %-20s n_pts=%4d 首末间隔=%4d 自然日 (~%d 交易日) "
                      "annual=%7.2f%% sharpe=%6.2f 末/首=%+.2f%%" % (
                          r["run_id"][-18:], len(dates), days, round(days * 5 / 7),
                          100 * (m.get("annual_return") or 0), m.get("sharpe") or 0,
                          100 * (eq[-1] / eq[0] - 1) if eq else 0))
        except Exception as e:
            print("  ", r["run_id"], "curve parse fail:", e)
    # 最大回撤日期口径
    m = json.loads(rows[-1]["metrics_json"] or "{}")
    print("\n最后一 run metrics:", json.dumps(m, ensure_ascii=False)[:600])
    # 交易笔数 vs 持仓快照
    rid = rows[-1]["run_id"]
    print("\n最后一 run 成交笔数=%d" % c.execute(
        "SELECT COUNT(*) FROM backtest_trade WHERE run_id=?", (rid,)).fetchone()[0])
    for s in c.execute("SELECT side, COUNT(*) n, SUM(pnl) p FROM backtest_trade "
                       "WHERE run_id=? GROUP BY side", (rid,)):
        print("   ", dict(s))

    sec("事件止损 / 时间止损 计数细分")
    for pat in ("强利空", "重大利空", "跌破成本", "跌破 MA", "峰值回撤", "强制复核", "持仓替换"):
        n = c.execute("SELECT COUNT(*) FROM signal WHERE reasons LIKE ?",
                      ("%" + pat + "%",)).fetchone()[0]
        ncyc = c.execute("SELECT COUNT(DISTINCT cycle_id) FROM signal WHERE reasons LIKE ?",
                         ("%" + pat + "%",)).fetchone()[0]
        print("  %-6s 行 %6d  周期 %3d" % (pat, n, ncyc))

    sec("signal 覆盖周期 vs cycle_log")
    have = {r[0] for r in c.execute("SELECT DISTINCT cycle_id FROM signal")}
    log = c.execute("SELECT cycle_id, ts, n_recs, status, error FROM cycle_log ORDER BY ts").fetchall()
    miss = [r for r in log if r["cycle_id"] not in have]
    print("cycle_log %d 条；signal 覆盖 %d；无 signal 的 %d 条" % (len(log), len(have), len(miss)))
    print("status 分布:", dict(Counter(r["status"] for r in log)))
    print("无 signal 的周期 status:", dict(Counter(r["status"] for r in miss)))
    print("例:", [(r["ts"][:16], r["status"], (r["error"] or "")[:60]) for r in miss[:8]])
    # n_recs 分布
    print("\nn_recs 分布:", dict(Counter(r["n_recs"] for r in log)))
    c.close()


if __name__ == "__main__":
    main()
