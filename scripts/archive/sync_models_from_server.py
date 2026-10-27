# -*- coding: utf-8 -*-
"""把服务器训好的模型同步到本机注册表（生产落地用）。

## 为什么需要专门脚本

服务器训练产出的模型在服务器的 `model_registry` 里；而实盘 `latest_model_for()`
读的是**本机**注册表。直接把 .joblib 拷过来是不够的——没有注册表行，实盘永远
不会用到它。

本脚本：
1. 读服务器导出的 `__rows.json`（注册表行 + 每个模型的 metrics）；
2. 把 .joblib 复制到本机 `data/models/`；
3. 以**逐字段复制**的方式插进本机 `model_registry`（metrics/params 原样保留，
   只把 `path` 改成本机路径），不做任何重算——避免口径二次解释；
4. 复核：打印本机 `latest_model_for(profile)` 现在解析到哪个版本。

用法：
    python scripts/sync_models_from_server.py --staging E:\\aiq-portable\\_modelsync
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config             # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging", required=True,
                    help="含 __rows.json 与 *.joblib 的目录")
    a = ap.parse_args()

    cfg = load_config()
    data_dir = Path(cfg["paths"]["data_dir"])
    models_dir = data_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(a.staging)
    rows = json.loads((staging / "__rows.json").read_text(encoding="utf-8"))
    print(f"待同步 {len(rows)} 个模型")
    store = SqliteStore(data_dir / cfg["paths"]["db_file"])

    for r in rows:
        mv = r["model_version"]
        src = staging / Path(r["path"]).name
        if not src.exists():
            print(f"  ✗ 缺文件 {src.name}（跳过 {mv}）")
            continue
        dst = models_dir / src.name
        shutil.copy2(src, dst)

        exist = store.query_one(
            "SELECT 1 AS x FROM model_registry WHERE model_version=?", (mv,))
        vals = {
            "model_version": mv,
            "kind": r.get("kind") or "lgb",
            "path": str(dst),
            "trained_at": r.get("trained_at"),
            "params_json": r.get("params_json") or "{}",
            "metrics_json": r.get("metrics_json") or "{}",
            "train_end_date": r.get("train_end_date"),
            "profile": r.get("profile"),
            "regime": r.get("regime"),
            "status": r.get("status") or "active",
        }
        if exist:
            # 已存在 → 只修路径与指标（幂等）
            store._conn.execute(
                "UPDATE model_registry SET path=?, metrics_json=?, train_end_date=?, "
                "params_json=?, profile=?, regime=?, status=? WHERE model_version=?",
                (vals["path"], vals["metrics_json"], vals["train_end_date"],
                 vals["params_json"], vals["profile"], vals["regime"],
                 vals["status"], mv))
            print(f"  ↻ 更新已有 {mv}")
        else:
            store._conn.execute(
                "INSERT INTO model_registry(model_version, kind, path, trained_at, "
                "params_json, metrics_json, train_end_date, profile, regime, status) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (vals["model_version"], vals["kind"], vals["path"],
                 vals["trained_at"], vals["params_json"], vals["metrics_json"],
                 vals["train_end_date"], vals["profile"], vals["regime"],
                 vals["status"]))
            print(f"  + 新增 {mv}  profile={vals['profile']}  "
                  f"train_end={vals['train_end_date']}")
        store._conn.commit()

    # 复核
    print("\n本机 latest_model_for 复核：")
    from aiq.pipeline.stages.ml import latest_model_for
    for pf in ("star", "main"):
        rec = latest_model_for(store, None, pf)
        if not rec:
            print(f"  {pf}: ✗ 取不到")
            continue
        m = json.loads(rec.get("metrics_json") or "{}")
        print(f"  {pf}: {rec['model_version']}  ic_test={m.get('ic_test')}  "
              f"特征数={m.get('n_features')}  train_end={rec.get('train_end_date')}  "
              f"file_ok={Path(rec.get('path') or '').exists()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
