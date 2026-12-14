# -*- coding: utf-8 -*-
"""D 审计：backtest_run 曲线窗口 / 0 成交却正收益取证。"""
import sqlite3
import json
import numpy as np

DB = "file:E:/aiq-portable/data/aiq.db?mode=ro"


def conn():
    c = sqlite3.connect(DB, uri=True, timeout=60)
    c.row_factory = sqlite3.Row
    return c


def main():
    c = conn()
    rows = c.execute("SELECT run_id, start, end, feature_version, metrics_json, curve_json,"
                     " config_json FROM backtest_run ORDER BY run_id").fetchall()
    print("%-22s %-10s %-10s %-7s | 曲线首日     曲线末日     点数 | 实窗口" % (
        "run_id", "start", "end", "feat"))
    for r in rows:
        try:
            cv = json.loads(r["curve_json"] or "{}")
            dts = cv.get("dates", [])
            eq = cv.get("equity", [])
        except Exception:
            dts, eq = [], []
        print("%-22s %-10s %-10s %-7s | %-12s %-12s %4d | %s~%s" % (
            r["run_id"][:22], (r["start"] or "")[:10], (r["end"] or "")[:10],
            (r["feature_version"] or "")[:7],
            (dts[0][:10] if dts else "-"), (dts[-1][:10] if dts else "-"), len(dts),
            (dts[0][:10] if dts else "-"), (dts[-1][:10] if dts else "-")))

    print("\n== 0 成交却 +31% 的 run (bt_20260811_081224) ==")
    r = c.execute("SELECT * FROM backtest_run WHERE run_id='bt_20260811_081224'").fetchone()
    cv = json.loads(r["curve_json"] or "{}")
    print("metrics:", r["metrics_json"])
    print("dates n=%d  首=%s 末=%s" % (len(cv.get("dates", [])),
                                       (cv.get("dates") or ["-"])[0],
                                       (cv.get("dates") or ["-"])[-1]))
    eq = cv.get("equity") or []
    print("equity n=%d 前5=%s 后3=%s" % (len(eq), [round(x, 2) for x in eq[:5]],
                                         [round(x, 2) for x in eq[-3:]]))
    cfg = json.loads(r["config_json"] or "{}")
    print("config keys:", list(cfg)[:12])
    nt = c.execute("SELECT COUNT(*) FROM backtest_trade WHERE run_id=?",
                   ("bt_20260811_081224",)).fetchone()[0]
    npos = c.execute("SELECT COUNT(*) FROM backtest_position WHERE run_id=?",
                     ("bt_20260811_081224",)).fetchone()[0]
    print("trades=%d positions=%d" % (nt, npos))

    print("\n== 10x 收益 run (bt_20260801_211449) ==")
    r = c.execute("SELECT * FROM backtest_run WHERE run_id='bt_20260801_211449'").fetchone()
    cv = json.loads(r["curve_json"] or "{}")
    eq = np.array(cv.get("equity") or [], dtype=float)
    dts = cv.get("dates") or []
    print("n=%d 首=%s 末=%s eq 首=%.0f 末=%.0f" % (
        len(eq), dts[0][:10] if dts else "-", dts[-1][:10] if dts else "-",
        eq[0], eq[-1]))
    if len(eq) > 2:
        rets = np.diff(eq) / eq[:-1]
        print("日收益: mean=%.5f std=%.5f max=%.4f min=%.4f n_extreme(>15%%)=%d" % (
            rets.mean(), rets.std(), rets.max(), rets.min(),
            int((np.abs(rets) > 0.15).sum())))
        print("最大单日: %.2f%% @ %s" % (100 * rets.max(),
                                         dts[int(np.argmax(rets))][:10]))
    print("metrics:", r["metrics_json"][:400])
    cfg = json.loads(r["config_json"] or "{}")
    print("config.trade_window:", {k: cfg.get("backtest", {}).get(k) for k in
                                   ("walk_forward", "fill_on", "rebalance_every", "max_drop")})
    # 交易笔数分布
    tr = c.execute("SELECT ts, symbol, side, price, qty FROM backtest_trade WHERE run_id=? "
                   "ORDER BY ts LIMIT 8", ("bt_20260801_211449",)).fetchall()
    for t in tr:
        print("   ", dict(t))
    print("   末 4 笔:")
    for t in c.execute("SELECT ts, symbol, side, price, qty FROM backtest_trade "
                       "WHERE run_id=? ORDER BY ts DESC LIMIT 4",
                       ("bt_20260801_211449",)):
        print("   ", dict(t))
    c.close()


if __name__ == "__main__":
    main()
