# -*- coding: utf-8 -*-
"""A/B 严格对等比较（2026-10-28）。

## 为什么要重做

之前两次比较都不公平：
  ① 第一次用 training-reported 的 ic_test（不同训练跑，不可比）
  ② 第二次比 Top-5 alpha，但新模型实际训练目标是 `ret_fwd_excess`
     （未行业中性），与在役的 `ret_fwd_ind_neutral` 不同 —— 预测的是不同的东西

## 本次方法（真正对等）

**两个模型都在同一批数据上、对同一个真值打分。**

    * 面板：eval_ab.build_panel(days=162)，2026-01-20 ~ 2026-09-17
    * 真值：面板的 `ret_fwd_ind_neutral`（= 生产标签口径）
    * 两个模型各自 predict → 得到两列分数
    * 对**同一个真值**算逐日 rank IC 和 Top-K alpha
    * 逐日配对差 → HAC(Newey-West, lag=20) t 检验

这样比较的是"哪个模型的分数更能预测我们真正想要的收益"，
与它们各自训练时用什么目标无关。

## 判据

  Bonferroni m=3 → |t_hac| >= 2.39 才算显著
  同时报告：IC 均值、ICIR、IC>0 占比、Top-5/Top-10 alpha 及其 t

## 用法

    python scripts/ab_fair_compare.py --a lgb_20261028_020803_main \
                                      --b lgb_20261027_133140_main --out ab.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def _hac_se(x, lag=20):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return None
    e = x - x.mean()
    s = float(e @ e) / n
    for L in range(1, min(lag, n - 1) + 1):
        s += 2.0 * (1.0 - L / (lag + 1.0)) * float(e[L:] @ e[:-L]) / n
    return float(np.sqrt(s / n)) if s > 0 else None


def _stats(per_day: list[float]) -> dict:
    a = np.asarray([v for v in per_day if np.isfinite(v)], dtype=float)
    if len(a) < 10:
        return {"n": len(a)}
    se = _hac_se(a)
    return {"n": int(len(a)), "mean": round(float(a.mean()), 6),
            "std": round(float(a.std(ddof=1)), 6),
            "ir": round(float(a.mean() / a.std(ddof=1)), 4) if a.std(ddof=1) > 0 else None,
            "pos_pct": round(float((a > 0).mean()), 4),
            "hac_t": round(float(a.mean() / se), 3) if se else None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="模型 A（候选）")
    ap.add_argument("--b", required=True, help="模型 B（在役）")
    ap.add_argument("--days", type=int, default=162)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore
    from aiq.ml.lgb_model import predict as model_predict
    from aiq.ml.registry import resolve_model_path
    from eval_ab import build_panel

    cfg = load_config()
    data_dir = Path(cfg["paths"]["data_dir"])
    store = SqliteStore(data_dir / cfg["paths"]["db_file"])

    def _path(ver: str) -> Path:
        row = store.query_one("SELECT path FROM model_registry WHERE model_version=?", (ver,))
        if not row:
            raise SystemExit(f"模型不存在: {ver}")
        p = Path(str(resolve_model_path(row["path"], data_dir)))
        if not p.exists():
            p = data_dir / "models" / Path(str(row["path"]).replace("\\", "/")).name
        return p

    pa, pb = _path(a.a), _path(a.b)
    print(f"A（候选）: {a.a}\n  文件 {pa.name}  存在={pa.exists()}")
    print(f"B（在役）: {a.b}\n  文件 {pb.name}  存在={pb.exists()}")
    if not (pa.exists() and pb.exists()):
        raise SystemExit("模型文件缺失")

    print("\n构建面板（复用缓存）...", flush=True)
    panel = build_panel(cfg, store, "main", days=a.days, verbose=False)
    fr = panel["frame"]
    fr["date"] = fr["date"].astype(str).str[:10]
    tgt = panel.get("target") or "ret_fwd_ind_neutral"
    print(f"  面板 {len(fr):,} 行 / {fr['date'].nunique()} 日")
    print(f"  **统一真值: {tgt}**（两个模型都对它打分）")

    dates = sorted(fr["date"].unique())
    rows = []
    fail_a = fail_b = 0
    for i, d in enumerate(dates, 1):
        sub = fr[fr["date"] == d].copy()
        if len(sub) < 100:
            continue
        rec = {"date": d, "symbol": sub["symbol"].values, "y": sub[tgt].values}
        ok_a = ok_b = True
        try:
            rec["pa"] = np.asarray(model_predict(str(pa), sub), dtype=float)
        except Exception as e:
            ok_a = False
            fail_a += 1
            if fail_a <= 2:
                print(f"  ✗ A 在 {d} 失败: {type(e).__name__}: {str(e)[:80]}", flush=True)
        try:
            rec["pb"] = np.asarray(model_predict(str(pb), sub), dtype=float)
        except Exception as e:
            ok_b = False
            fail_b += 1
            if fail_b <= 2:
                print(f"  ✗ B 在 {d} 失败: {type(e).__name__}: {str(e)[:80]}", flush=True)
        if ok_a and ok_b:
            rows.append(rec)
        if i % 40 == 0:
            print(f"  [{i}/{len(dates)}] 有效 {len(rows)} 日", flush=True)

    if not rows:
        print("✗ 无有效日")
        return 1
    print(f"\n有效 {len(rows)} 日（A 失败 {fail_a}, B 失败 {fail_b}）")

    # ---- 逐日 IC ----
    ic_a, ic_b, ic_d = [], [], []
    alpha_a = {5: [], 10: []}
    alpha_b = {5: [], 10: []}
    for rec in rows:
        y = pd.Series(rec["y"])
        ok = y.notna()
        if ok.sum() < 100:
            continue
        yv = y[ok]
        pa = pd.Series(rec["pa"][ok.values])
        pb = pd.Series(rec["pb"][ok.values])
        # IC
        ia = pa.rank().corr(yv.rank())
        ib = pb.rank().corr(yv.rank())
        if np.isfinite(ia) and np.isfinite(ib):
            ic_a.append(float(ia)); ic_b.append(float(ib)); ic_d.append(float(ia - ib))
        # Top-K alpha（相对当日全市场中位）
        med = yv.median()
        for k in (5, 10):
            ta = yv.iloc[np.argsort(-pa.values)[:k]].mean() - med
            tb = yv.iloc[np.argsort(-pb.values)[:k]].mean() - med
            alpha_a[k].append(float(ta)); alpha_b[k].append(float(tb))

    print("\n" + "=" * 74)
    print("① 统一真值下的预测能力（同一批日、同一个 ret_fwd_ind_neutral）")
    print("=" * 74)
    sa, sb = _stats(ic_a), _stats(ic_b)
    sd = _stats(ic_d)
    print(f"  {'指标':<10}{'A（候选）':>14}{'B（在役）':>14}{'A−B':>12}")
    for key in ("mean", "std", "ir", "pos_pct", "hac_t", "n"):
        va, vb = sa.get(key), sb.get(key)
        dd = sd.get(key)
        fmt = "{:>14.6f}" if key in ("mean", "std") else "{:>14.4f}"
        print(f"  {key:<10}" + (fmt.format(va) if va is not None else " " * 14)
              + (fmt.format(vb) if vb is not None else " " * 14)
              + (fmt.format(dd) if key == "mean" and dd is not None else ""))
    print(f"\n  逐日 IC 差 A−B: mean={sd.get('mean')}  HAC t={sd.get('hac_t')}")
    print(f"  判定阈值 |t|>=2.39（Bonferroni m=3）")

    print("\n" + "=" * 74)
    print(f"② Top-K 净 alpha（相对当日全市场中位）")
    print("=" * 74)
    res_alpha = {}
    for k in (5, 10):
        aa, ab = _stats(alpha_a[k]), _stats(alpha_b[k])
        n = min(len(alpha_a[k]), len(alpha_b[k]))
        diff = np.array(alpha_a[k][:n]) - np.array(alpha_b[k][:n])
        sdd = _stats(diff.tolist())
        print(f"\n  Top-{k}:")
        print(f"    A: alpha={aa.get('mean'):+.6f}  t={aa.get('hac_t'):+.2f}  n={aa.get('n')}")
        print(f"    B: alpha={ab.get('mean'):+.6f}  t={ab.get('hac_t'):+.2f}  n={ab.get('n')}")
        print(f"    Δalpha={sdd.get('mean'):+.6f}  HAC t={sdd.get('hac_t'):+.2f}")
        res_alpha[k] = {"A": aa, "B": ab, "diff": sdd}

    print("\n" + "=" * 74)
    print("③ 最终判定")
    print("=" * 74)
    t_ic = sd.get("hac_t")
    t_a5 = res_alpha[5]["diff"].get("hac_t")
    t_a10 = res_alpha[10]["diff"].get("hac_t")
    thr = 2.39
    print(f"  IC 差      t={t_ic}   {'显著' if t_ic and abs(t_ic) >= thr else '不显著'}")
    print(f"  Top-5 Δ   t={t_a5}   {'显著' if t_a5 and abs(t_a5) >= thr else '不显著'}")
    print(f"  Top-10 Δ  t={t_a10}   {'显著' if t_a10 and abs(t_a10) >= thr else '不显著'}")
    verdict = "无可靠差异"
    if t_ic and abs(t_ic) >= thr:
        verdict = "A 更好" if t_ic > 0 else "B 更好"
    elif t_a5 and abs(t_a5) >= thr:
        verdict = "A 更好（Top-5）" if t_a5 > 0 else "B 更好（Top-5）"
    print(f"\n  >>> 结论：{verdict}")

    out = {"A": a.a, "B": a.b, "target": tgt, "n_days": len(rows),
           "ic": {"A": sa, "B": sb, "diff": sd},
           "alpha": res_alpha, "verdict": verdict}
    if a.out:
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写入 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
