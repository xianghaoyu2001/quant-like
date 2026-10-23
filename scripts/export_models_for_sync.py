# -*- coding: utf-8 -*-
"""在服务器上导出待同步的模型（注册表行 + artifact），供本机 sync 使用。

产物目录 `<out>/`：
  __rows.json   — 注册表行（model_version/kind/path/trained_at/params_json/
                  metrics_json/train_end_date/profile/regime/status）
  *.joblib      — 对应 artifact

用法：
    python scripts/export_models_for_sync.py --versions lgb_x_star lgb_y_main \
        --out ~/modelsync
    python scripts/export_models_for_sync.py --latest-per-profile --out ~/modelsync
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

COLS = ("model_version, kind, path, trained_at, params_json, metrics_json, "
        "train_end_date, profile, regime, status")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", nargs="*")
    ap.add_argument("--latest-per-profile", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    if a.latest_per_profile:
        for pf in ("star", "main"):
            r = store.query_one(
                f"SELECT {COLS} FROM model_registry WHERE kind='lgb' AND regime IS NULL "
                "AND profile IS ? AND status!='retired' "
                "ORDER BY trained_at DESC LIMIT 1", (pf,))
            if r:
                rows.append(dict(r))
    for v in a.versions or []:
        r = store.query_one(
            f"SELECT {COLS} FROM model_registry WHERE model_version=?", (v,))
        if r and dict(r)["model_version"] not in {x["model_version"] for x in rows}:
            rows.append(dict(r))

    if not rows:
        print("✗ 没有匹配的模型")
        return 2

    for r in rows:
        src = Path(r["path"])
        if not src.exists():
            print(f"  ✗ artifact 不存在: {src}")
            continue
        shutil.copy2(src, out / src.name)
        m = json.loads(r.get("metrics_json") or "{}")
        print(f"  ✓ {r['model_version']}  profile={r['profile']}  "
              f"train_end={r['train_end_date']}  ic={m.get('ic_test')}  "
              f"feat={m.get('n_features')}  → {src.name} "
              f"({src.stat().st_size // 1024}KB)")
    (out / "__rows.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n导出 {len(rows)} 个模型到 {out}（__rows.json + artifacts）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
