# -*- coding: utf-8 -*-
"""按**文件路径**比较两个模型（不碰生产注册表）。

## 为什么需要

`eval_ab.py` 按 `model_version` 从注册表取模型——评估候选模型时注册它会让它
**立刻变成生产 active 模型**（`latest_model_for` 取最新）。评估阶段不该有这种副作用。

本脚本直接吃 .joblib 路径，产出与 eval_ab 同口径的三组指标：
1. 逐日 Rank IC（对原始 20 日收益 `ret_fwd`）
2. **净 Top-K alpha**（每日取 top-K，alpha = 组合收益 − 当日全池均值 − 成本）
3. 逐日配对 t 检验（日 IC 自相关 → 必须配对，不能当独立样本）

用法：
    python scripts/compare_model_files.py --track star \
        --a E:\\path\\candidate.joblib --b E:\\path\\baseline.joblib --k 5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config          # noqa: E402
from aiq.ml.lgb_model import predict as lgb_predict  # noqa: E402


def per_day(frame: pd.DataFrame, pred: np.ndarray, tgt: str, k: int,
            cost: float):
    """逐日 (rank_ic, 净 alpha)。"""
    d = frame[["date"]].copy()
    d["pred"] = np.asarray(pred, dtype=float)
    d["tgt"] = pd.to_numeric(frame[tgt], errors="coerce").to_numpy(dtype=float)
    ics, alphas = {}, {}
    for dt, g in d.groupby("date"):
        g = g[np.isfinite(g["pred"]) & np.isfinite(g["tgt"])]
        if len(g) < 20 or g["pred"].nunique() < 3:
            continue
        key = str(dt)[:10]
        ic, _ = spearmanr(g["pred"], g["tgt"])
        if np.isfinite(ic):
            ics[key] = float(ic)
        kk = min(k, len(g))
        top = g.nlargest(kk, "pred")["tgt"].mean()
        base = g["tgt"].mean()
        alphas[key] = float(top - base - cost)
    return ics, alphas


def paired(a: dict, b: dict) -> tuple[float, float, int]:
    common = sorted(set(a) & set(b))
    if len(common) < 10:
        return float("nan"), float("nan"), len(common)
    da = np.array([a[c] for c in common])
    db = np.array([b[c] for c in common])
    diff = da - db
    sd = diff.std(ddof=1)
    t = float(diff.mean() / (sd / np.sqrt(len(diff)))) if sd > 0 else 0.0
    return float(diff.mean()), t, len(common)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", required=True, choices=["star", "main"])
    ap.add_argument("--a", required=True, help="候选模型 .joblib")
    ap.add_argument("--b", required=True, help="基线模型 .joblib")
    ap.add_argument("--k", type=int, default=None)
    a = ap.parse_args()

    cfg = load_config()
    data_dir = Path(cfg["paths"]["data_dir"])
    panels = sorted((data_dir / "cache").glob(f"eval_panel_{a.track}_100d*.pkl"))
    if not panels:
        print(f"✗ 无 {a.track} 的评估面板")
        return 2
    p = joblib.load(panels[-1])
    fr = p["frame"]
    tgt = p.get("raw_target") or "ret_fwd"
    k = a.k if a.k else int((p.get("top_k") or 5))
    cost = float(p.get("cost_rate") or 0.0)
    print(f"面板 {panels[-1].name}  {len(fr):,} 行  目标={tgt}  k={k}  "
          f"单次成本={cost:.4f}")

    res = {}
    for label, path in (("A候选", a.a), ("B基线", a.b)):
        if not Path(path).exists():
            print(f"✗ {label} 模型不存在: {path}")
            return 2
        pred = lgb_predict(path, fr)
        ics, alphas = per_day(fr, pred, tgt, k, cost)
        res[label] = (ics, alphas)
        print(f"  {label}: IC={np.mean(list(ics.values())):+.4f}  "
              f"净alpha={np.mean(list(alphas.values())):+.4f}  n={len(ics)}日")

    (ia, aa), (ib, ab) = res["A候选"], res["B基线"]
    print("\n== 逐日配对（A − B；正 = 候选更好）")
    for name, x, y in (("Rank IC", ia, ib), ("净 alpha", aa, ab)):
        d, t, n = paired(x, y)
        if np.isfinite(t):
            verdict = ("候选更好" if t >= 2.5 else ("基线更好" if t <= -2.5 else
                       ("倾向候选" if t >= 1.5 else
                        ("倾向基线" if t <= -1.5 else "无差异"))))
            print(f"  {name:9s}: Δ={d:+.5f}  t={t:+.2f}  n={n}日  【{verdict}】")
    # 预测相关（等价性前置）
    pa = np.asarray(lgb_predict(a.a, fr), dtype=float)
    pb = np.asarray(lgb_predict(a.b, fr), dtype=float)
    ok = np.isfinite(pa) & np.isfinite(pb)
    rho = pd.Series(pa[ok]).rank().corr(pd.Series(pb[ok]).rank())
    print(f"\n  预测逐日秩相关 = {rho:+.4f}"
          f"{'（>0.95 → 两模型几乎等价，A/B 意义有限）' if rho > 0.95 else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
