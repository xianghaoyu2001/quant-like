# -*- coding: utf-8 -*-
"""用 HAC 重审 2026-10-23 的 A/B 结论（Codex 模型评估 P0-6）。

## 背景

旧 A/B 用**朴素**配对 t（假设逐日 alpha 独立）判显著。但策略持有 h=20 日、
逐日观测是**重叠**的 → 残差强自相关，朴素 t 被系统性放大。审计指出这类
"显著提升"需要按重叠收益与实验次数修正。

本脚本读入已保存的 A/B JSON（含逐日 `alpha_series` / `ic_series`），
用与 `aiq.ml.eval_holdout` 相同的 Newey-West(Bartlett) HAC 实现重算配对 t，
并同时给出：
  - 朴素 t（旧结论依据）
  - HAC t（lag=HAC_LAG=20）
  - Bonferroni 阈值（比较次数 m 时可配）
  - 逐日胜率、均值差

## 用法

    python scripts/reaudit_ab_hac.py --json <file> [--json <file2>] --lag 20 --m 1
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def hac_se(x: np.ndarray, lag: int) -> float | None:
    """Newey-West(Bartlett) HAC 标准误（与 eval_holdout._hac_se 同实现）。"""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return None
    m = float(x.mean())
    e = x - m
    s2 = float(np.sum(e * e)) / n
    for L in range(1, min(lag, n - 1) + 1):
        w = 1.0 - L / (lag + 1.0)
        s2 += 2.0 * w * float(np.sum(e[L:] * e[:-L])) / n
    if s2 <= 0:
        return None
    return math.sqrt(s2 / n)


def _series(rep: dict, kind: str) -> dict[str, float]:
    if kind == "alpha":
        arr = (rep.get("topk") or {}).get("alpha_series") or []
    else:
        arr = (rep.get("ic") or {}).get("ic_series") or []
    return {str(d)[:10]: float(v) for d, v in arr
            if v is not None and np.isfinite(float(v))}


def analyse(path: Path, lag: int, m: int, kind: str) -> int:
    d = json.loads(path.read_text(encoding="utf-8"))
    reports = d.get("reports") or []
    if len(reports) < 2:
        print(f"  {path.name}: reports < 2，跳过")
        return 0
    print(f"\n{'=' * 78}")
    print(f"{path.name}   window={d.get('window')}  days={d.get('days')}  "
          f"k={d.get('k')}  target={d.get('target')}")
    print("=" * 78)

    a, b = reports[0], reports[1]
    sa, sb = _series(a, kind), _series(b, kind)
    common = sorted(set(sa) & set(sb))
    if len(common) < 10:
        print(f"  共同日期仅 {len(common)} 天，无法配对")
        return 0
    va = np.array([sa[x] for x in common], dtype=float)
    vb = np.array([sb[x] for x in common], dtype=float)
    diff = va - vb
    mean_a, mean_b = float(va.mean()), float(vb.mean())
    mean_d = float(diff.mean())
    std_d = float(diff.std(ddof=1))
    se_naive = std_d / math.sqrt(len(diff)) if std_d > 0 else None
    se_h = hac_se(diff, lag)
    t_naive = (mean_d / se_naive) if (se_naive and se_naive > 0) else None
    t_hac = (mean_d / se_h) if (se_h and se_h > 0) else None
    # Bonferroni 双侧 0.05：|t| >= z_{1-0.025/m}
    thr_bonf = _bonf_threshold(m)

    print(f"  A = {a.get('label')}   （{kind} 均值 {mean_a:+.6f}）")
    print(f"  B = {b.get('label')}   （{kind} 均值 {mean_b:+.6f}）")
    print(f"  配对天数 {len(common)}   均值差 A-B = {mean_d:+.6f}")
    print(f"  朴素 SE = {se_naive:.6f}  → t_naive = "
          f"{t_naive:+.2f}" if t_naive else "  朴素 t 不可算")
    print(f"  HAC  SE = {se_h:.6f}  → t_hac   = "
          f"{t_hac:+.2f}" if t_hac else "  HAC t 不可算")
    print(f"  阈值：|t|>=2.00（单次 5%）：{'显著' if t_hac and abs(t_hac) >= 2 else '不显著'}   "
          f"|t|>={thr_bonf}（Bonferroni m={m}）："
          f"{'显著' if t_hac and abs(t_hac) >= thr_bonf else '不显著'}")
    print(f"  A 胜出天数 {int((diff > 0).sum())}/{len(diff)} "
          f"= {(diff > 0).mean() * 100:.1f}%")
    if t_naive and t_hac:
        print(f"  ⚠ HAC 相对朴素 t 的收缩：{abs(t_hac) / abs(t_naive) * 100:.1f}%")

    old_v = (d.get("verdicts") or [{}])[0]
    print(f"\n  旧结论：{old_v.get('verdict')}  winner={old_v.get('winner')}")
    for r in (old_v.get("reasons") or []):
        print(f"    - {r}")
    # 用 HAC 重新判定
    if t_hac is None:
        verdict = "无法判定"
    elif abs(t_hac) < thr_bonf:
        verdict = "不显著（HAC 修正后无法区分）"
    else:
        verdict = f"{'A' if t_hac > 0 else 'B'} 显著更优（HAC t={t_hac:+.2f}）"
    print(f"  重审结论：{verdict}")
    return 0


def _norm_ppf(p: float) -> float:
    """标准正态分位（Acklam 近似，足够用于阈值）。"""
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    dd = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
          3.754408661907416e+00]
    pl = 0.02425
    if p < pl:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((dd[0] * q + dd[1]) * q + dd[2]) * q + dd[3]) * q + 1)
    if p > 1 - pl:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
                ((((dd[0] * q + dd[1]) * q + dd[2]) * q + dd[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def _bonf_threshold(m: int) -> float:
    if m <= 1:
        return 1.96
    return float(np.round(_norm_ppf(1 - 0.05 / (2 * m)), 2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="append", required=True)
    ap.add_argument("--lag", type=int, default=20)
    ap.add_argument("--m", type=int, default=1,
                    help="Bonferroni 比较次数（本次看了几组 A/B）")
    ap.add_argument("--kind", default="alpha", choices=("alpha", "ic"))
    a = ap.parse_args()
    for f in a.json:
        p = Path(f)
        if not p.exists():
            print(f"缺失: {f}")
            continue
        analyse(p, a.lag, a.m, a.kind)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
