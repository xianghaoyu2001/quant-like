# -*- coding: utf-8 -*-
"""回填现役模型的 ic_test_refit（2026-10-26）。

## 为什么需要

审计 P0-3：注册表里的 `ic_test` 是**选择模型**（早停选出的那个）在 test 上的成绩，
而实际部署的是**回灌模型**（另一份数据 + 另一批树数）。两者不同 → 部署文件的真实
表现从未被测量。

新训练的模型已有 `ic_test_refit`（train.py 里 P0-3 修复加入）。但**旧模型没有**，
所以无法公平比较新旧。本脚本对指定模型离线补算这一项：加载**部署文件本身**，
在 held-out test 面板上预测一次，按同口径算逐日 rank IC。

## 口径

与 `lgb_model._daily_ic_stats` 完全一致（训练/早停/注册用的都是它）：
逐日截面 Spearman(pred, target) → 均值 = IC，均值/标准差 = ICIR。

target 取面板的 `target` 列（= 该轨合并配置下的训练目标，通常
`ret_fwd_ind_neutral`）。

## 用法

    python scripts/backfill_refit_ic.py --models v1,v2,... [--days 162] [--json out.json]
    python scripts/backfill_refit_ic.py --auto      # 自动取 main 轨在役的前 N 个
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


def run(models: list[str] | None, auto: bool, days: int, out_json: str | None) -> int:
    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore
    from aiq.ml import registry
    from aiq.ml.lgb_model import _daily_ic_stats, predict
    from aiq.ml.registry import resolve_model_path
    from eval_ab import build_panel

    cfg = load_config()
    data_dir = Path(cfg["paths"]["data_dir"])
    store = SqliteStore(data_dir / cfg["paths"]["db_file"])

    panel = build_panel(cfg, store, "main", days=days, verbose=False)
    frame = panel["frame"]
    target = panel["target"]
    eval_dates = set(str(d) for d in panel["eval_dates"])
    sub = frame[frame["date"].astype(str).isin(eval_dates)].copy()
    y = pd.to_numeric(sub[target], errors="coerce").to_numpy()
    ok = ~np.isnan(y)
    sub, y = sub[ok], y[ok]
    print(f"测试面板：{len(sub):,} 行 / {len(eval_dates)} 个评估日 / 目标 {target}")
    print(f"窗口：{min(eval_dates)} ~ {max(eval_dates)}\n")

    if auto and not models:
        rows = list(store.query(
            "SELECT model_version FROM model_registry WHERE kind='lgb' "
            "AND profile='main' AND (status IS NULL OR status!='retired') "
            "ORDER BY trained_at DESC LIMIT 6"))
        models = [r["model_version"] for r in rows]

    results = {}
    print(f"{'模型':<30} {'IC_test_refit':>14} {'ICIR':>8} {'天数':>6} {'树数':>6}")
    print("-" * 70)
    for ver in models:
        row = store.query_one(
            "SELECT path, metrics_json FROM model_registry WHERE model_version=?",
            (ver,))
        if not row:
            print(f"{ver:<30}  （不在注册表）")
            continue
        mpath = resolve_model_path(row["path"], data_dir)
        if not Path(mpath).exists():
            # 2026-10-26：旧注册项的 path 可能是**另一台机器的绝对路径**
            # （如 E:\aiq-portable\data\models\xxx.joblib）。按文件名在
            # 本机 data_dir/models/ 下找同名文件，找到就用。
            _base = Path(str(row["path"]).replace("\\", "/")).name
            _alt = data_dir / "models" / _base
            if _alt.exists():
                mpath = _alt
            else:
                print(f"{ver:<30}  （文件缺失 {mpath} / 兜底 {_alt}）")
                continue
        try:
            pred = predict(mpath, sub)
            ic, icir, ndays = _daily_ic_stats(sub["date"], pred, y)
        except Exception as e:  # noqa: BLE001
            print(f"{ver:<30}  预测失败: {str(e)[:40]}")
            continue
        reg = json.loads(row["metrics_json"] or "{}")
        ntree = None
        try:
            from aiq.ml.lgb_model import _load_runtime
            rt = _load_runtime(str(mpath))
            mdl = rt["model"]
            mdl0 = mdl[0] if isinstance(mdl, list) else mdl
            ntree = getattr(mdl0, "n_estimators", None) or \
                (mdl0.booster_.num_trees() if hasattr(mdl0, "booster_") else None)
        except Exception:  # noqa: BLE001
            pass
        results[ver] = {
            "ic_test_refit": None if ic is None else float(ic),
            "icir_test_refit": None if icir is None else float(icir),
            "days": int(ndays or 0),
            "n_estimators": ntree,
            "registry_ic_test": reg.get("ic_test"),
            "registry_train_end": reg.get("train_end_date"),
        }
        r = results[ver]
        print(f"{ver:<30} {r['ic_test_refit'] if r['ic_test_refit'] is None else round(r['ic_test_refit'],6):>14} "
              f"{(round(r['icir_test_refit'],3) if r['icir_test_refit'] is not None else 'NA'):>8} "
              f"{r['days']:>6} {str(r['n_estimators']):>6}")
        if r["registry_ic_test"] is not None and r["ic_test_refit"] is not None:
            print(f"{'':<30}  注册表 ic_test(选择模型)={r['registry_ic_test']:.6f} → "
                  f"实差 {r['ic_test_refit'] - r['registry_ic_test']:+.6f}")

    if out_json and results:
        Path(out_json).write_text(json.dumps(results, indent=2, ensure_ascii=False),
                                  encoding="utf-8")
        print(f"\n已写入 {out_json}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="")
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--days", type=int, default=162)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    ms = [x.strip() for x in a.models.split(",") if x.strip()]
    return run(ms, a.auto, a.days, a.json)


if __name__ == "__main__":
    raise SystemExit(main())
