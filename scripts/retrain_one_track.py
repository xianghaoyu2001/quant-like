# -*- coding: utf-8 -*-
"""训练单条轨（供服务器重训链调用）。

    python scripts/retrain_one_track.py --profile star
    python scripts/retrain_one_track.py            # profile=None → 合并模型

与 `aiq.cli train` 的区别：后者不支持分轨（只训 profile=None 的合并模型）。
"""
from __future__ import annotations

import argparse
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=None,
                    help="star / main / 省略=合并模型（profile=None）")
    a = ap.parse_args()

    cfg = load_config()
    ml = cfg["ml"]
    print(f"[retrain] profile={a.profile}  "
          f"drop_features_extra={ml.get('drop_features_extra')}  "
          f"extra_factors={ml.get('extra_factors')}  "
          f"label_mode={ml.get('label_mode')}  n_seeds={ml.get('n_seeds')}  "
          f"feature_workers={ml.get('feature_workers')}", flush=True)

    # ⚠️ **必须显式传 boards**：`run_training` 的 boards 为空时不按板块过滤
    # （train.py:363 `symbols_track = list(symbols_all)`），即 profile 只影响
    # 注册表标签、不影响样本！2026-10-24 实盘踩到：只传 profile='star' 导致
    # 用全部 5,509 只训练却注册成科创模型（日志: 训练 3,438,708 行 而科创应 686,625）。
    boards = None
    if a.profile:
        from aiq.profiles import profile_spec
        boards = [str(b) for b in (profile_spec(cfg, a.profile).get("boards") or [])] or None
    print(f"[retrain] boards={boards}")

    t0 = time.time()
    try:
        ver = run_training(cfg, profile=a.profile, boards=boards)
    except Exception as e:  # noqa: BLE001
        print(f"[retrain] ✗ 训练异常: {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
        return 1
    el = (time.time() - t0) / 60
    print(f"[retrain] ✓ 完成 model_version={ver}  用时 {el:.1f} 分钟", flush=True)

    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    row = store.query_one(
        "SELECT metrics_json, train_end_date, profile, path FROM model_registry "
        "WHERE model_version=?", (ver,))
    if row:
        m = json.loads(row["metrics_json"] or "{}")
        print(f"[retrain] ic_test={m.get('ic_test')}  icir={m.get('icir_test')}  "
              f"ic_valid={m.get('ic_valid')}  auc_fit={m.get('auc_fit')}  "
              f"特征数={m.get('n_features')}  train_end={row['train_end_date']}  "
              f"path={row['path']}", flush=True)
        out = Path(cfg["paths"]["data_dir"]) / "logs" / f"retrain_{a.profile or 'union'}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "version": ver, "profile": row["profile"],
            "train_end": row["train_end_date"], "path": row["path"],
            "minutes": round(el, 1), "metrics": m}, ensure_ascii=False, indent=1),
            encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
