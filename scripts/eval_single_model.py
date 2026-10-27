# -*- coding: utf-8 -*-
"""单模型在固定窗口上的真实 IC 评估（2026-10-27）。

## 为什么要单独写

训练脚本里记录的 `ic_test` / `ic_test_refit` 是在**训练当时的数据**上算的。
今天发现 `turnover_rate` 在 2026-08-17 起量纲从"小数"变成"百分数"（差 100 倍），
而**测试窗口 2026-01-20 ~ 2026-09-17 包含 8-17 之后** —— 于是：

  * 训练数据（≤ 2025-11-20）是干净的 → **模型权重没问题**
  * 测试段 8~9 月的 `f_turnover` 被污染 → **记录下来的 ic_test 失真**

数据修复后必须重算，才能知道模型的真实能力。

## 方法

复用 `eval_ab.build_panel`（与 compare_runs 同一面板），
对固定窗口逐日算 rank IC，给出 mean / ICIR / HAC t。

## 用法

    python scripts/eval_single_model.py --ver lgb_20261027_133140_main --days 162
    python scripts/eval_single_model.py --ver <ver> --days 162 --out eval.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))


def _hac_se(x: np.ndarray, lag: int = 20) -> float | None:
    """Newey-West(Bartlett) 标准误。"""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return None
    e = x - x.mean()
    s = float(e @ e) / n
    for L in range(1, min(lag, n - 1) + 1):
        w = 1.0 - L / (lag + 1.0)
        s += 2.0 * w * float(e[L:] @ e[:-L]) / n
    if s <= 0:
        return None
    return float(np.sqrt(s / n))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ver", required=True, help="model_version")
    ap.add_argument("--track", default="main")
    ap.add_argument("--days", type=int, default=162)
    ap.add_argument("--profile", default="main")
    ap.add_argument("--out", default="")
    ap.add_argument("--rebuild", action="store_true",
                    help="重建评估面板（数据内容变了必须加；面板缓存键只含日期范围+版本，"
                         "不含数据内容，与特征缓存是同一类漏）")
    a = ap.parse_args()

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore
    from eval_ab import build_panel

    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])

    print(f"模型 {a.ver}  窗口 {a.days} 日  track={a.track}")
    print("构建评估面板（会复用特征缓存）...")
    panel = build_panel(cfg, store, a.track, days=a.days, verbose=True,
                        rebuild=a.rebuild)
    frame: pd.DataFrame = panel["frame"]
    target = panel.get("target") or "ret_fwd_ind_neutral"
    eval_dates = panel.get("eval_dates") or []
    print(f"  面板 {len(frame):,} 行 / {frame['date'].nunique()} 日 / 目标 {target}")

    # 载入模型
    import joblib

    from aiq.ml.registry import resolve_model_path
    row = store.query_one(
        "SELECT model_version, path FROM model_registry WHERE model_version=?",
        (a.ver,))
    if not row:
        print(f"✗ 注册表里没有 {a.ver}")
        return 1
    mp = Path(str(resolve_model_path(row["path"], Path(cfg["paths"]["data_dir"]))))
    if not mp.exists():
        alt = Path(cfg["paths"]["data_dir"]) / "models" / Path(
            str(row["path"]).replace("\\", "/")).name
        if alt.exists():
            mp = alt
    art = joblib.load(mp)
    cols = list(art.get("cols") or [])
    print(f"  模型文件 {mp.name}  {len(cols)} 列")

    from aiq.ml.lgb_model import predict as _predict

    # 逐日预测（predict 内部做填充+缩放+多 seed 平均）
    dates = sorted(frame["date"].astype(str).str[:10].unique())
    per_day = []
    for i, d in enumerate(dates, 1):
        sub = frame[frame["date"].astype(str).str[:10] == d]
        if len(sub) < 30:
            continue
        try:
            sc = np.asarray(_predict(str(mp), sub), dtype=float)
        except Exception as e:  # noqa: BLE001
            print(f"  ✗ {d} 预测失败: {type(e).__name__}: {str(e)[:80]}")
            continue
        y = pd.to_numeric(sub[target], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(sc) & np.isfinite(y)
        if ok.sum() < 20:
            continue
        ic = pd.Series(sc[ok]).rank().corr(pd.Series(y[ok]).rank())
        if np.isfinite(ic):
            per_day.append((d, float(ic), int(ok.sum())))
        if i % 40 == 0:
            print(f"  [{i}/{len(dates)}] {d}  累计 {len(per_day)} 日")

    if not per_day:
        print("✗ 没有有效交易日")
        return 1
    ics = np.array([x[1] for x in per_day], dtype=float)
    mean_ic = float(ics.mean())
    std_ic = float(ics.std(ddof=1)) if len(ics) > 1 else 0.0
    icir = mean_ic / std_ic if std_ic > 0 else float("nan")
    se = _hac_se(ics)
    hac_t = (mean_ic / se) if se else float("nan")

    print("\n" + "=" * 62)
    print(f"结果：{a.ver}")
    print("=" * 62)
    print(f"  有效交易日   {len(per_day)}（{per_day[0][0]} ~ {per_day[-1][0]}）")
    print(f"  mean rank IC {mean_ic:+.6f}")
    print(f"  std          {std_ic:.6f}")
    print(f"  ICIR         {icir:+.4f}")
    print(f"  HAC t        {hac_t:+.2f}   （lag=20，|t|>2 才算显著非零）")

    if a.out:
        Path(a.out).write_text(json.dumps({
            "model_version": a.ver, "target": target,
            "days_requested": a.days, "days_used": len(per_day),
            "window": [per_day[0][0], per_day[-1][0]],
            "mean_ic": round(mean_ic, 8), "std_ic": round(std_ic, 8),
            "icir": round(icir, 6) if np.isfinite(icir) else None,
            "hac_t": round(hac_t, 4) if np.isfinite(hac_t) else None,
            "daily_ic": [[d, round(v, 6), n] for d, v, n in per_day],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写入 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
