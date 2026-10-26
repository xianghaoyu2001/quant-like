# -*- coding: utf-8 -*-
"""两个训练变体的**配对**对比（HAC）—— 用于最终上线判定（2026-10-26）。

## 为什么不能只看 ic_test

`server_grid` 结果里的 `ic_test` 是两个独立训练各自在**同一 test 段**上算的
**日均 IC**。比较两个均值会忽略逐日相关性（同一天两只模型的 IC 高度相关），
朴素 t 检验会严重高估显著性 —— 这正是 Codex 审计 P0-6 指出的问题：旧 A/B
用朴素配对 t 得出 t=3.04，按 HAC 重算只有 t=1.65。

本脚本走 `eval_ab.build_panel` 同一面板，直接用 `eval_holdout` 的
`_daily_ic_stats` / `topk_alpha`（含 HAC）比较两个模型，输出：
  - 逐日 IC 差（A−B）的 HAC t
  - Top-K 净 alpha 差的 HAC t
  - 判据：|t_hac| >= 2.0（单次 5%）；多组比较时用 Bonferroni 阈值

## 用法

    python scripts/compare_runs.py --a <result_a.json> --b <result_b.json>
    # 或直接给 model_version
    python scripts/compare_runs.py --a-ver lgb_x_main --b-ver lgb_y_main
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
sys.path.insert(0, str(ROOT / "scripts"))


def _hac_se(x: np.ndarray, lag: int = 20) -> float | None:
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


def _ver_from_result(p: Path) -> str:
    d = json.loads(p.read_text(encoding="utf-8"))
    return str(d.get("model_version") or "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default=None, help="A 的 server_grid 结果 json")
    ap.add_argument("--b", default=None, help="B 的 server_grid 结果 json")
    ap.add_argument("--a-ver", default=None)
    ap.add_argument("--b-ver", default=None)
    ap.add_argument("--days", type=int, default=162)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--m", type=int, default=1, help="Bonferroni 比较次数")
    a = ap.parse_args()

    ver_a = a.a_ver or (_ver_from_result(Path(a.a)) if a.a else None)
    ver_b = a.b_ver or (_ver_from_result(Path(a.b)) if a.b else None)
    if not ver_a or not ver_b:
        print("需要 --a/--b 或 --a-ver/--b-ver")
        return 1

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore
    from aiq.ml.eval_holdout import topk_alpha
    from aiq.ml.lgb_model import predict
    from aiq.ml.registry import resolve_model_path
    from eval_ab import build_panel

    cfg = load_config()
    data_dir = Path(cfg["paths"]["data_dir"])
    store = SqliteStore(data_dir / cfg["paths"]["db_file"])
    track = "main"
    kk = int(a.k or (cfg.get("signals") or {}).get("top_k_recommend", 5) or 5)

    panel = build_panel(cfg, store, track, days=a.days, verbose=False)
    frame = panel["frame"]
    target = panel["target"]
    dates = set(str(d) for d in panel["eval_dates"])
    sub = frame[frame["date"].astype(str).isin(dates)].copy()
    print(f"面板：{len(sub):,} 行 / {len(dates)} 日 / 目标 {target}")
    print(f"窗口：{min(dates)} ~ {max(dates)}\n")

    def _pred(ver: str) -> np.ndarray:
        row = store.query_one(
            "SELECT path FROM model_registry WHERE model_version=?", (ver,))
        if not row:
            raise SystemExit(f"注册表无 {ver}")
        p = resolve_model_path(row["path"], data_dir)
        if not Path(p).exists():
            alt = data_dir / "models" / Path(str(row["path"]).replace("\\", "/")).name
            if alt.exists():
                p = alt
            else:
                raise SystemExit(f"{ver} 模型文件缺失: {row['path']}")
        return np.asarray(predict(p, sub), dtype=float)

    pa, pb = _pred(ver_a), _pred(ver_b)
    y = sub[target].to_numpy(dtype=float)
    dd = sub["date"].to_numpy()

    # 逐日 IC（HAC 需要序列）
    import pandas as pd
    ica = pd.Series(pa, index=range(len(pa)))
    icb = pd.Series(pb, index=range(len(pb)))
    df = pd.DataFrame({"d": dd, "y": y, "pa": pa, "pb": pb})
    ica_s, icb_s = {}, {}
    for d, g in df.groupby("d"):
        if len(g) < 5:
            continue
        _a = g[["pa", "y"]].dropna()
        _b = g[["pb", "y"]].dropna()
        if len(_a) >= 5:
            ica_s[str(d)] = float(_a["pa"].corr(_a["y"], method="spearman"))
        if len(_b) >= 5:
            icb_s[str(d)] = float(_b["pb"].corr(_b["y"], method="spearman"))
    common = sorted(set(ica_s) & set(icb_s))
    da = np.array([ica_s[x] for x in common])
    db = np.array([icb_s[x] for x in common])
    diff = da - db
    se_h = _hac_se(diff)
    t_hac = float(diff.mean() / se_h) if se_h else None
    se_n = diff.std(ddof=1) / math.sqrt(len(diff)) if len(diff) > 1 else None
    t_n = float(diff.mean() / se_n) if se_n else None

    print("=== 逐日 rank IC 配对（A − B）===")
    print(f"  A {ver_a}: mean_IC = {da.mean():+.6f}")
    print(f"  B {ver_b}: mean_IC = {db.mean():+.6f}")
    print(f"  Δ = {diff.mean():+.6f}   n_days={len(diff)}")
    print(f"  朴素 t = {t_n:+.2f}（不可信：逐日 IC 强自相关）")
    print(f"  HAC  t = {t_hac:+.2f}" if t_hac else "  HAC  t 无法计算")

    ka = topk_alpha(pa, y, dd, k=kk)
    kb = topk_alpha(pb, y, dd, k=kk)
    print(f"\n=== Top-{kk} 净 alpha ===")
    print(f"  A: alpha={ka.get('alpha_mean')}  t_hac={ka.get('alpha_t_hac')} "
          f"days={ka.get('n_days')} unresolved={ka.get('n_unresolved')}")
    print(f"  B: alpha={kb.get('alpha_mean')}  t_hac={kb.get('alpha_t_hac')} "
          f"days={kb.get('n_days')} unresolved={kb.get('n_unresolved')}")
    sa = {x[0]: x[1] for x in (ka.get("alpha_series") or [])}
    sb = {x[0]: x[1] for x in (kb.get("alpha_series") or [])}
    sc = sorted(set(sa) & set(sb))
    if len(sc) >= 10:
        ad = np.array([sa[x] for x in sc]) - np.array([sb[x] for x in sc])
        se2 = _hac_se(ad)
        t2 = float(ad.mean() / se2) if se2 else None
        print(f"  配对 Δalpha = {ad.mean():+.6f}  n={len(sc)}  HAC t = "
              f"{t2:+.2f}" if t2 else "  配对 HAC t 无法计算")

    # ---- 判定 ----
    from scipy.stats import norm
    thr = float(norm.ppf(1 - 0.05 / (2 * max(a.m, 1))))
    print(f"\n=== 判定（Bonferroni m={a.m}，阈值 |t|>={thr:.2f}）===")
    if t_hac is None:
        print("  IC 差无法判定")
    elif abs(t_hac) < thr:
        print(f"  IC：不显著（|{t_hac:+.2f}| < {thr:.2f}）→ 两模型无可靠差异")
    else:
        print(f"  IC：{'A' if t_hac > 0 else 'B'} 显著{'更优' if t_hac > 0 else '更差'}"
              f"（HAC t={t_hac:+.2f}）")
    print("\n注意：ic_test 的均值差**不能**单独当作上线依据；以上配对检验才是。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

