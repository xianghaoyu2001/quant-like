# -*- coding: utf-8 -*-
"""检查今天新注册的模型 + 各轨当前 active 模型。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.data.sqlite_store import SqliteStore

s = SqliteStore(Path(r"E:\aiq-portable\data\aiq.db"))
cols = [r["name"] for r in s.query("PRAGMA table_info(model_registry)")]
print("model_registry 列:", cols, "\n")

rows = s.query("SELECT * FROM model_registry WHERE trained_at>='2026-10-23T13' "
               "ORDER BY trained_at")
print(f"== 13:00 之后注册的模型 {len(rows)} 个")
for r in rows:
    print(f"  {r['model_version']:28s} profile={str(r.get('profile')):5s} "
          f"status={str(r.get('status')):8s} train_end={r.get('train_end_date')} "
          f"trained={str(r.get('trained_at'))[:19]}")
    mj = r.get("metrics_json")
    if mj:
        import json
        try:
            m = json.loads(mj)
            keys = ("ic_test", "icir_test", "auc_fit", "auc_y_buy", "label_h",
                    "label_mode", "target_col", "metrics_source", "horizon",
                    "test_days", "n_features")
            print("      " + "  ".join(f"{k}={m[k]}" for k in keys if k in m))
        except Exception as e:  # noqa: BLE001
            print(f"      metrics 解析失败: {e}")

print("\n== 各轨当前 active 模型")
for pf in ("star", "main", None):
    r = s.query("SELECT model_version, trained_at, status FROM model_registry "
                "WHERE kind='lgb' AND regime IS NULL AND profile IS ? "
                "AND (status IS NULL OR status!='retired') "
                "ORDER BY trained_at DESC LIMIT 1", (pf,))
    print(f"  profile={str(pf):5s} → {r[0]['model_version'] if r else '无'}"
          f"  ({str(r[0]['trained_at'])[:19] if r else ''})")

print("\n== 模型文件是否存在")
from aiq.ml.registry import resolve_model_path
for r in rows:
    p = resolve_model_path(r.get("path"), r"E:\aiq-portable\data")
    print(f"  {r['model_version']:28s} {'OK' if p and Path(p).exists() else '缺失!'} {p}")
