# -*- coding: utf-8 -*-
"""冗余特征聚类：按 |ρ| 阈值把模型特征聚成"信息重复组"，每组只留 gain 最高的一个。

## 为什么做

2026-10-24 的 `dedup` 实验证明：删掉 5 个"轨内常数或完全重复"的列，
**主板配对 t=+9.38**。在 SNR≈1%（IC 0.10 → R² 0.01）的问题上，
减少无信息维度比增加容量有效。

但那 5 列只是 |ρ|>0.9999 的**完全重复**。更宽阈值下可能还有成组的高相关特征
（如同一逻辑窗口的多个变体），它们提供的信息高度重叠却各自稀释分裂机会。

## 方法

1. 用**逐日截面秩**算相关（排除逐日常量造成的伪相关，与模型学到的口径一致）；
2. 贪心聚类：按 gain 从高到低，把与该簇代表 |ρ|>阈值 的特征并入同簇；
3. 每簇只保留 gain 最高者 → 得到"可裁剪清单"（不裁代表）。

输出可直接作为 `ml.drop_features_extra` 的候选。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.data.sqlite_store import SqliteStore
from aiq.ml.registry import resolve_model_path

THRESH = 0.95
DATA = Path(r"E:\aiq-portable\data")
s = SqliteStore(DATA / "aiq.db")


def model_of(profile):
    r = s.query_one(
        "SELECT model_version, path FROM model_registry WHERE kind='lgb' "
        "AND regime IS NULL AND profile IS ? AND status!='retired' "
        "ORDER BY trained_at DESC LIMIT 1", (profile,))
    art = joblib.load(resolve_model_path(r["path"], DATA))
    m = art.get("lgb_model") or art.get("model")
    imp = np.asarray(m.feature_importances_, dtype=float)
    imp = imp / max(imp.sum(), 1) * 100
    return r["model_version"], art, dict(zip(art["cols"], imp))


for pf in ("main", "star"):
    mv, art, gain = model_of(pf)
    cols = list(art["cols"])
    panels = sorted((DATA / "cache").glob(f"eval_panel_{pf}_100d*.pkl"))
    if not panels:
        print(f"{pf}: 无面板")
        continue
    fr = joblib.load(panels[-1])["frame"]
    use = [c for c in cols if c in fr.columns]
    print(f"\n===== 轨 {pf}  模型 {mv}  {len(use)} 列")

    sub = fr[["date"] + use].copy()
    for c in use:
        sub[c] = pd.to_numeric(sub[c], errors="coerce").astype("float32")
    ranks = sub.groupby("date")[use].rank(pct=True)
    C = ranks.corr().fillna(0.0)

    order = sorted(use, key=lambda c: -gain.get(c, 0))
    clusters: list[list[str]] = []
    assigned: set[str] = set()
    for c in order:
        if c in assigned:
            continue
        grp = [c]
        assigned.add(c)
        for d in use:
            if d in assigned:
                continue
            if abs(float(C.loc[c, d])) > THRESH:
                grp.append(d)
                assigned.add(d)
        clusters.append(grp)

    mult = [g for g in clusters if len(g) > 1]
    drops = [d for g in mult for d in g[1:]]
    saved = sum(gain.get(d, 0) for d in drops)
    print(f"  |ρ|>{THRESH} 的簇 {len(clusters)} 个，其中多元簇 {len(mult)} 个")
    for g in mult:
        print(f"    保留 {g[0]:22s}({gain.get(g[0], 0):5.2f}%)  "
              f"可删 {', '.join(f'{d}({gain.get(d, 0):.2f}%)' for d in g[1:])}")
    print(f"  合计可删 {len(drops)} 列，占当前 gain {saved:.2f}%")
    print(f"  候选: {json.dumps(drops, ensure_ascii=False)}")
