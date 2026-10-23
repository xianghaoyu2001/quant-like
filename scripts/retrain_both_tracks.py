# -*- coding: utf-8 -*-
"""两轨顺序重训（生产落地）。

为什么需要这个脚本：CLI `aiq.cli train` 只训合并模型（profile=None），
分轨训练必须直接调 `run_training(cfg, profile=...)`（与 server_grid 一致）。

顺序执行 star → main：star 会建立特征缓存，main 直接复用，避免重复构建。

用法：
    python scripts/retrain_both_tracks.py
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config             # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402
from aiq.pipeline.train import run_training    # noqa: E402


def main() -> int:
    cfg = load_config()
    dv = cfg["ml"]
    print("=" * 70)
    print("重训配置摘要：")
    for k in ("drop_features_extra", "extra_factors", "label_transform",
              "fit_labels", "label_mode", "n_seeds", "cv_folds"):
        print(f"  ml.{k:22s} = {dv.get(k)}")
    for pf in ("star", "main"):
        p = (cfg.get("profiles") or {}).get(pf) or {}
        print(f"  轨 {pf}: label_industry_neutral={p.get('label_industry_neutral')} "
              f"min_group={p.get('label_min_group')}")
    print("=" * 70)

    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    out = {}
    for pf in ("star", "main"):
        print(f"\n>>> 开始训练 轨={pf}  {time.strftime('%H:%M:%S')}", flush=True)
        t0 = time.time()
        try:
            ver = run_training(cfg, profile=pf)
        except Exception as e:  # noqa: BLE001
            print(f"✗ 轨 {pf} 训练异常: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
            out[pf] = {"error": f"{type(e).__name__}: {e}"}
            continue
        el = (time.time() - t0) / 60
        print(f"✓ 轨 {pf} 完成 model_version={ver}  用时 {el:.1f} 分钟", flush=True)
        row = store.query_one(
            "SELECT metrics_json, train_end_date FROM model_registry "
            "WHERE model_version=?", (ver,))
        m = json.loads(row["metrics_json"]) if row and row["metrics_json"] else {}
        out[pf] = {"version": ver, "minutes": round(el, 1),
                   "train_end": row["train_end_date"] if row else None,
                   "ic_test": m.get("ic_test"), "icir_test": m.get("icir_test"),
                   "ic_valid": m.get("ic_valid"), "auc_fit": m.get("auc_fit"),
                   "n_features": m.get("n_features")}
        print(f"    ic_test={m.get('ic_test')}  icir={m.get('icir_test')}  "
              f"auc_fit={m.get('auc_fit')}  特征数={m.get('n_features')}", flush=True)

    print("\n" + "=" * 70)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    Path(cfg["paths"]["data_dir"], "logs", "retrain_both_tracks.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
