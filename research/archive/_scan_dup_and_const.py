# -*- coding: utf-8 -*-
"""在模型实际使用的 109 列里扫『真重复』与『轨内常数』。

两类问题各有用处：
- 真重复（原始值 ρ=1.0）：纯冗余维度 → 可裁掉，减少过拟合面；
- 轨内常数（该轨内方差为 0）：零信息但会占分裂机会 → 可裁掉。
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.data.sqlite_store import SqliteStore
from aiq.ml.registry import resolve_model_path

s = SqliteStore(Path(r"E:\aiq-portable\data\aiq.db"))
r = s.query_one("SELECT model_version, path FROM model_registry WHERE kind='lgb' "
                "AND profile='main' ORDER BY trained_at DESC LIMIT 1")
art = joblib.load(resolve_model_path(r["path"], r"E:\aiq-portable\data"))
cols = list(art["cols"])
model = art.get("lgb_model") or art.get("model")
gain = np.asarray(model.feature_importances_, dtype=float) / max(
    np.asarray(model.feature_importances_, dtype=float).sum(), 1) * 100
gmap = dict(zip(cols, gain))
print(f"模型 {r['model_version']}  列 {len(cols)}  gain 合计 {gain.sum():.1f}%")

for track, panel_glob in (("main", "eval_panel_main_100d*.pkl"),
                          ("star", "eval_panel_star_100d*.pkl")):
    cands = sorted(Path(r"E:\aiq-portable\data\cache").glob(panel_glob))
    if not cands:
        continue
    d = joblib.load(cands[-1])
    df = d["frame"] if isinstance(d, dict) else d
    use = [c for c in cols if c in df.columns]
    sub = df[use].apply(pd.to_numeric, errors="coerce")

    print(f"\n===== 轨 {track}（面板 {cands[-1].name}，{len(sub):,} 行）")

    # 1) 轨内常数
    const = [c for c in use if sub[c].nunique(dropna=True) <= 1]
    print(f"  轨内常数（方差 0，零信息）: {len(const)} 个")
    for c in const:
        print(f"    {c:26s} gain {gmap.get(c, 0):.2f}%   取值={sorted(sub[c].dropna().unique())[:3]}")

    # 2) 真重复（原始值相关 = 1.0）
    C = sub.corr(method="spearman").fillna(0.0)
    dup = []
    for i, a in enumerate(use):
        for b in use[i + 1:]:
            if abs(float(C.loc[a, b])) > 0.9999:
                dup.append((a, b, gmap.get(a, 0), gmap.get(b, 0)))
    print(f"  真重复（|ρ|>0.9999）: {len(dup)} 对")
    for a, b, ga, gb in dup:
        print(f"    {a:24s}({ga:.2f}%)  ~  {b:24s}({gb:.2f}%)"
              f"   → 建议裁掉低 gain 的 {b if gb <= ga else a}")
