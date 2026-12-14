# -*- coding: utf-8 -*-
"""D 审计：回测曲线含 200 日 warmup 平盘段 → 指标口径失真量化。"""
import sqlite3
import json
import math
import numpy as np

DB = "file:E:/aiq-portable/data/aiq.db?mode=ro"


def conn():
    c = sqlite3.connect(DB, uri=True, timeout=60)
    c.row_factory = sqlite3.Row
    return c


def metrics(eq, rf=0.02):
    eq = np.asarray(eq, dtype=float)
    if len(eq) < 3:
        return {}
    rets = np.diff(eq) / eq[:-1]
    ny = (len(eq) - 1) / 252.0
    ar = (eq[-1] / eq[0]) ** (1 / ny) - 1 if ny > 0 else 0.0
    av = np.std(rets, ddof=1) * math.sqrt(252) if len(rets) > 1 else 0.0
    return {"total": eq[-1] / eq[0] - 1, "annual": ar, "vol": av,
            "sharpe": (ar - rf) / av if av > 1e-12 else 0.0,
            "n": len(eq), "zero_days": int((rets == 0).sum())}


def main():
    c = conn()
    rows = c.execute("SELECT run_id, start, end, metrics_json, curve_json, feature_version "
                     "FROM backtest_run WHERE feature_version IN ('replay','bt') "
                     "ORDER BY run_id").fetchall()
    print("%-22s %-6s %5s %5s %5s | %9s %9s %7s | %9s %9s %7s" % (
        "run_id", "ver", "n", "flat", "act", "annual_all", "annual_act",
        "shr_all", "annual_act", "vol_act", "shr_act"))
    seen = set()
    for r in rows:
        key = (r["metrics_json"] or "")[:200]
        if key in seen:
            continue
        seen.add(key)
        cv = json.loads(r["curve_json"] or "{}")
        eq = cv.get("equity") or []
        if len(eq) < 5:
            continue
        eq = np.asarray(eq, dtype=float)
        d = np.abs(np.diff(eq))
        nz = np.nonzero(d > 1e-9)[0]
        flat = int(nz[0]) if len(nz) else 0     # 平盘前缀（首个变动前的点数）
        m_all = metrics(eq)
        m_act = metrics(eq[flat:]) if len(eq) - flat > 3 else {}
        print("%-22s %-6s %5d %5d %5d | %9.2f%% %9.2f%% %7.2f | %9.2f%% %9.2f%% %7.2f" % (
            r["run_id"][:22], (r["feature_version"] or "")[:5], m_all["n"], flat,
            m_all["n"] - flat, 100 * m_all["annual"], 100 * m_act.get("annual", 0),
            m_all["sharpe"], 100 * m_act.get("annual", 0), 100 * m_act.get("vol", 0),
            m_act.get("sharpe", 0)))
    print("\n说明：flat=首个净值变动前的点数（200 日 warmup 平盘段，占曲线比例见下）")
    print("      annual_all/vol_all = 现行 compute_metrics 口径（含平盘段）")
    print("      *_act = 剔除平盘段后的真实交易窗口口径")
    c.close()


if __name__ == "__main__":
    main()
