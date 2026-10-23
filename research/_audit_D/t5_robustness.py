# -*- coding: utf-8 -*-
"""task-12 稳健性：把 h=20 / k=5 的两条路径结论做分半检验与去极值检验。

读 eval_rules.py 的 JSON（含逐日 net 序列），不重跑面板。
"""
import json
import sys

sys.path.insert(0, r"E:\ai-quant")
import numpy as np

from aiq.ml.eval_holdout import compare_variants, newey_west_t

PATH = r"E:\ai-quant\research\_audit_D\t5_rules_main.json"
blob = json.load(open(PATH, encoding="utf-8"))


HOLD = 20


def rep(rows, name):
    for r in rows:
        if r["name"] == name:
            return {"daily_net": r["daily_net"], "mean_net": r["mean_net"],
                    "n_trades": r["n_trades"],
                    "rule": {"hold": HOLD}}
    raise KeyError(name)


def split_half(series, frac=0.5):
    n = len(series)
    k = int(n * frac)
    return series[:k], series[k:]


def winsorize(series, q=0.05):
    v = np.array([x for _d, x in series], dtype=float)
    lo, hi = np.quantile(v, q), np.quantile(v, 1 - q)
    return [[d, float(np.clip(x, lo, hi))] for d, x in series]


for h in ("20",):
    prod = blob["prod"][h]
    rec = blob["rec"][h]
    base_p = rep(prod, "baseline(无风控)")
    base_r = rep(rec, "baseline(无风控)")
    print("=" * 88)
    print(f"h={h}  k={blob['k']}  稳健性检验（生产预测路径 / 214 笔推荐路径）")
    print("=" * 88)
    for name in ("止损 12%", "止损 8%", "移动止盈 15%", "止盈 15%", "MA20 止损（要求均线走平/上）"):
        vp = rep(prod, name)
        vr = rep(rec, name) if any(r["name"] == name for r in rec) else None
        print(f"\n-- {name} --")
        # 全窗口
        c = compare_variants(base_p, vp, hac_lags=HOLD)
        print("  生产预测 全窗口   Δ=%+.4f  HAC t=%s  判定=%s" % (
            c["delta"], None if c["nw"] is None or c["nw"]["t_nw"] is None
            else round(c["nw"]["t_nw"], 2), c["verdict"]))
        # 分半
        for i, (a, b) in enumerate(zip(split_half(base_p["daily_net"]),
                                       split_half(vp["daily_net"]))):
            ca = compare_variants({"daily_net": a}, {"daily_net": b},
                                  hac_lags=HOLD)
            t = (ca["nw"] or {}).get("t_nw")
            print("  生产预测 第%d半(%2d日) Δ=%+.4f  HAC t=%s  判定=%s" % (
                i + 1, len(a), ca["delta"],
                None if t is None else round(t, 2), ca["verdict"]))
        # 去极值
        cw = compare_variants({"daily_net": winsorize(base_p["daily_net"])},
                              {"daily_net": winsorize(vp["daily_net"])},
                              hac_lags=HOLD)
        tw = (cw["nw"] or {}).get("t_nw")
        print("  生产预测 winsor5%%  Δ=%+.4f  HAC t=%s  判定=%s" % (
            cw["delta"], None if tw is None else round(tw, 2), cw["verdict"]))
        if vr is not None:
            cr = compare_variants(base_r, vr, hac_lags=HOLD)
            tr = (cr["nw"] or {}).get("t_nw")
            print("  214 推荐  全窗口   Δ=%+.4f  HAC t=%s  判定=%s  (n=%d)" % (
                cr["delta"], None if tr is None else round(tr, 2),
                cr["verdict"], cr["n_days"]))

print("\n" + "=" * 88)
print("样本量对照")
print("=" * 88)
print("生产预测路径 h=20：%d 决策日 / %d 笔；推荐路径：%d 决策日 / %d 笔" % (
    len(base_p["daily_net"]), base_p["n_trades"],
    len(base_r["daily_net"]), base_r["n_trades"]))
