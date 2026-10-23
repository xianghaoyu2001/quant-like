# -*- coding: utf-8 -*-
"""T5 生产语义组合的稳健性：分半 + winsor（HAC L=20）。

读 t5_prod_combos.json 的逐日净收益，不做任何重新模拟。
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aiq.ml.eval_holdout import compare_variants

P = Path("research/_audit_D/t5_prod_combos.json")
blob = json.loads(P.read_text(encoding="utf-8"))
H = 20


def series(track, name):
    return blob[track]["rows"][name]["daily_net"]


def win(series, q=0.05):
    v = np.array([x for _d, x in series], float)
    lo, hi = np.quantile(v, q), np.quantile(v, 1 - q)
    return [[d, float(np.clip(x, lo, hi))] for d, x in series]


def halves(series):
    k = len(series) // 2
    return series[:k], series[k:]


def show(track, a, b):
    sa, sb = series(track, a), series(track, b)
    print(f"\n-- {track}: {b}  vs  {a}（当前）--")
    variants = [("全窗口", sa, sb)]
    k = len(sa) // 2
    variants.append((f"第1半({k}日)", sa[:k], sb[:k]))
    variants.append((f"第2半({len(sa)-k}日)", sa[k:], sb[k:]))
    variants.append(("winsor5%", win(sa), win(sb)))
    for label, xa, xb in variants:
        c = compare_variants({"daily_net": xa}, {"daily_net": xb},
                             hac_lags=H)
        t = (c.get("nw") or {}).get("t_nw")
        print(f"  {label:<12} Δ={c['delta']*100:+.2f}%  "
              f"HAC t={('—' if t is None else f'{t:+.2f}')}  {c['verdict']}")


print("=" * 90)
print("T5 生产语义：当前实盘 vs 候选（H=20，分半/winsor）")
print("=" * 90)
show("main", "当前实盘 8%/20%/无MA", "12%/20%/无MA")
show("main", "当前实盘 8%/20%/无MA", "8%/10%/无MA")
show("main", "当前实盘 8%/20%/无MA", "12%/15%/无MA")
show("main", "当前实盘 8%/20%/无MA", "旧实盘 8%/10%/MA20")
show("star", "当前实盘 12%/20%/无MA", "8%/20%/无MA")
show("star", "当前实盘 12%/20%/无MA", "8%/10%/无MA")
show("star", "当前实盘 12%/20%/无MA", "12%/20%/MA10")
show("star", "当前实盘 12%/20%/无MA", "仅MA10")
show("star", "当前实盘 12%/20%/无MA", "旧实盘 12%/15%/MA10")
