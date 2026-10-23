# -*- coding: utf-8 -*-
"""跨轨迁移实验：主板模型能不能预测科创股票？（回答"该不该一起训练"）

## 逻辑

- **自轨**：star 模型 → star 面板、main 模型 → main 面板 = 各自上限
- **跨轨**：main 模型 → star 面板、star 模型 → main 面板
  - 跨轨 IC 接近自轨 → 两轨共享同一套信号结构 → **一起训练可能更好**（数据翻倍）
  - 跨轨 IC ≈ 0 或为负 → 两轨是不同问题 → **必须分开训练**

⚠️ 面板里 `target` / `raw_target` 是**列名字符串**（不是数组、也不是 frame 的列名本身），
   必须用它们去 frame 里取列。第一版直接把键当列名 → 两个目标都被静默跳过。

⚠️ 推理必须走 `lgb_model.predict`：它负责把 f_industry_code 按训练时的
   category dtype + 显式 categories 重编码；直接 `model.predict` 会报
   "train and valid dataset categorical_feature do not match"。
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
s = SqliteStore(Path(r"E:\aiq-portable\data\aiq.db"))


def load_panel(track: str):
    cands = sorted(CACHE.glob(f"eval_panel_{track}_100d*.pkl"))
    return joblib.load(cands[-1]) if cands else None


def load_model(track: str):
    r = s.query_one(
        "SELECT model_version, path FROM model_registry WHERE kind='lgb' "
        "AND regime IS NULL AND profile IS ? AND status!='retired' "
        "ORDER BY trained_at DESC LIMIT 1", (track,))
    return r["model_version"], r["path"]


def daily_ic(frame: pd.DataFrame, pred, tgt_col: str):
    d = frame[["date", "symbol"]].copy()
    d["pred"] = np.asarray(pred, dtype=float)
    d["tgt"] = pd.to_numeric(frame[tgt_col], errors="coerce").to_numpy(dtype=float)
    out = []
    for dt, g in d.groupby("date"):
        g = g[np.isfinite(g["pred"]) & np.isfinite(g["tgt"])]
        if len(g) < 20 or g["pred"].nunique() < 3:
            continue
        ic, _ = spearmanr(g["pred"], g["tgt"])
        if np.isfinite(ic):
            out.append((str(dt)[:10], float(ic)))
    if len(out) < 10:
        return None
    arr = np.array([v for _, v in out], dtype=float)
    return {"mean": float(arr.mean()),
            "se": float(arr.std(ddof=1) / np.sqrt(len(arr))),
            "n": len(arr), "series": dict(out)}


models = {t: load_model(t) for t in ("star", "main")}
panels = {t: load_panel(t) for t in ("star", "main")}

for t, p in panels.items():
    print(f"面板 {t}: {'缺失' if p is None else p['frame'].shape}  "
          f"raw_target 列={p.get('raw_target') if p else '-'}  "
          f"target 列={p.get('target') if p else '-'}")

results = {}
for ptrack, p in panels.items():
    if p is None:
        continue
    fr = p["frame"]
    tgts = []
    for label, key in (("raw(原始收益)", "raw_target"), ("train(训练目标)", "target")):
        col = p.get(key)
        if isinstance(col, str) and col in fr.columns:
            tgts.append((label, col))
    print(f"\n[{ptrack} 面板] 可用目标: {[c for _, c in tgts]}")
    for mtrack, (mv, mpath) in models.items():
        try:
            pred = lgb_predict(mpath, fr)
        except Exception as e:  # noqa: BLE001
            print(f"  {mtrack} → {ptrack}: predict 失败 {type(e).__name__}: {e}")
            continue
        for label, col in tgts:
            r = daily_ic(fr, pred, col)
            if not r:
                print(f"  {mtrack} → {ptrack} [{label}]: 有效天数不足")
                continue
            results[(mtrack, ptrack, col)] = r
            tag = "自轨" if mtrack == ptrack else "跨轨"
            print(f"  [{tag}] {mtrack:5s}模型 → {ptrack:5s} {label:14s} "
                  f"IC={r['mean']:+.4f} (se {r['se']:.4f}, {r['n']}日)")

print("\n== 跨轨迁移结论")
for ptrack, p in panels.items():
    if p is None:
        continue
    col = p.get("raw_target")
    own = results.get((ptrack, ptrack, col))
    other = "main" if ptrack == "star" else "star"
    tr = results.get((other, ptrack, col))
    if own and tr:
        ratio = tr["mean"] / own["mean"] if own["mean"] else float("nan")
        verdict = ("共享信号强 → 可考虑联合训练" if ratio > 0.5
                   else ("部分共享 → 联合训练收益有限" if ratio > 0.2
                         else "几乎不共享 → 必须分轨训练"))
        print(f"  {ptrack:5s}: 自轨={own['mean']:+.4f}  跨轨({other})={tr['mean']:+.4f}  "
              f"保留率={ratio:6.1%}  {verdict}")
    else:
        print(f"  {ptrack:5s}: 数据不足，无法判定")

# 两轨"因子的截面结构"相似度：用各轨自身的预测分与对方预测分的秩相关
if all(p is not None for p in panels.values()):
    print("\n== 补充：两轨模型在同一面板上的预测分秩相关（越高说明两模型看到同样的东西）")
    for ptrack, p in panels.items():
        if p is None:
            continue
        fr = p["frame"]
        ps = {}
        for mtrack, (mv, mpath) in models.items():
            try:
                ps[mtrack] = np.asarray(lgb_predict(mpath, fr), dtype=float)
            except Exception:  # noqa: BLE001
                pass
        if len(ps) == 2:
            ok = np.isfinite(ps["star"]) & np.isfinite(ps["main"])
            rho = pd.Series(ps["star"][ok]).rank().corr(
                pd.Series(ps["main"][ok]).rank())
            print(f"  {ptrack:5s} 面板: Spearman(star模型分, main模型分) = {rho:+.4f}  n={int(ok.sum()):,}")
