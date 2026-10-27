# -*- coding: utf-8 -*-
"""决定性实验：**联合训练（两轨合并）是否优于分轨训练**。

在两轨各自的面板上评三个模型，并做逐日配对比较：
- `star`  = 科创自轨模型
- `main`  = 主板自轨模型
- `union` = 两轨合并训练的一个模型（profile=None）

判定：在**某一轨的面板**上，union 与该轨自轨模型的逐日配对 t。
|t| >= 2.5 才算有差异（日 IC 高度自相关，不能当独立样本）。

⚠️ 口径护栏：训练集若覆盖评估窗口（train_end >= 面板起始日），IC 是样本内的，
   该行标 ⚠ 并跳过配对比较。
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.data.sqlite_store import SqliteStore
from aiq.ml.lgb_model import predict as lgb_predict
from aiq.ml.registry import resolve_model_path

CACHE = Path(r"E:\aiq-portable\data\cache")
DATA = Path(r"E:\aiq-portable\data")
UNION_FILE = DATA / "models" / "union_20261023_232834.joblib"

s = SqliteStore(DATA / "aiq.db")


def latest(track):
    r = s.query_one(
        "SELECT model_version, path, train_end_date FROM model_registry "
        "WHERE kind='lgb' AND regime IS NULL AND profile IS ? AND status!='retired' "
        "ORDER BY trained_at DESC LIMIT 1", (track,))
    return r["model_version"], resolve_model_path(r["path"], DATA), r["train_end_date"]


def daily_ic(frame, pred, col):
    d = frame[["date"]].copy()
    d["pred"] = np.asarray(pred, dtype=float)
    d["tgt"] = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float)
    out = {}
    for dt, g in d.groupby("date"):
        g = g[np.isfinite(g["pred"]) & np.isfinite(g["tgt"])]
        if len(g) < 20 or g["pred"].nunique() < 3:
            continue
        ic, _ = spearmanr(g["pred"], g["tgt"])
        if np.isfinite(ic):
            out[str(dt)[:10]] = float(ic)
    arr = np.array(list(out.values()), dtype=float)
    return out, float(arr.mean()) if len(arr) else float("nan")


models = {
    "star": latest("star"),
    "main": latest("main"),
    "union": ("lgb_20261023_232834", str(UNION_FILE), "2025-11-19"),
}
print("模型:")
for k, (mv, p, te) in models.items():
    print(f"  {k:6s} {mv:26s} train_end={te}  exists={Path(p).exists()}")
print()

panels = {}
for t in ("star", "main"):
    cands = sorted(CACHE.glob(f"eval_panel_{t}_100d*.pkl"))
    panels[t] = joblib.load(cands[-1]) if cands else None

res = {}
print(f"{'面板':6s}{'模型':8s}{'IC(raw)':>10s}{'天数':>6s}  备注")
print("-" * 62)
for ptrack, p in panels.items():
    if p is None:
        continue
    fr = p["frame"]
    col = p["raw_target"]
    for k, (mv, path, te) in models.items():
        try:
            pred = lgb_predict(path, fr)
        except Exception as e:  # noqa: BLE001
            print(f"{ptrack:6s}{k:8s}  predict 失败: {type(e).__name__}: {str(e)[:40]}")
            continue
        series, mean = daily_ic(fr, pred, col)
        res[(k, ptrack)] = series
        start = min(series) if series else ""
        ins = sum(1 for d in series if te and d <= te)
        flag = f"⚠样本内 {ins}/{len(series)}" if ins else ""
        print(f"{ptrack:6s}{k:8s}{mean:>+10.4f}{len(series):>6d}  {flag}")

print("\n== 逐日配对：union vs 该轨自轨模型（正 Δ = 联合训练更好）")
for ptrack in ("star", "main"):
    own = res.get((ptrack, ptrack))
    uni = res.get(("union", ptrack))
    if not own or not uni:
        print(f"  {ptrack:5s}: 数据不足")
        continue
    common = sorted(set(own) & set(uni))
    a = np.array([uni[d] for d in common])
    b = np.array([own[d] for d in common])
    diff = a - b
    sd = diff.std(ddof=1)
    t = float(diff.mean() / (sd / np.sqrt(len(diff)))) if sd > 0 else 0.0
    verdict = ("联合更好" if t >= 2.5 else ("自轨更好" if t <= -2.5 else
               ("倾向联合" if t >= 1.5 else ("倾向自轨" if t <= -1.5 else "无差异"))))
    print(f"  {ptrack:5s} 面板: ΔIC={diff.mean():+.4f}  t={t:+.2f}  "
          f"n={len(common)}日  【{verdict}】")
