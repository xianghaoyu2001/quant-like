# -*- coding: utf-8 -*-
"""导出新模型完整 metrics，确认 refit / 切分口径。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.data.sqlite_store import SqliteStore

s = SqliteStore(Path(r"E:\aiq-portable\data\aiq.db"))
for mv in ("lgb_20261023_170902_star", "20261023_053247_main"):
    r = s.query_one("SELECT metrics_json, train_end_date, trained_at FROM model_registry "
                    "WHERE model_version=?", (mv,))
    if not r:
        print(f"{mv}: 不存在")
        continue
    print(f"\n===== {mv}  train_end={r['train_end_date']} trained={r['trained_at'][:19]}")
    try:
        m = json.loads(r["metrics_json"])
    except Exception as e:  # noqa: BLE001
        print("  解析失败:", e)
        continue
    for k in sorted(m):
        v = m[k]
        if isinstance(v, (dict, list)) and len(str(v)) > 160:
            v = str(v)[:160] + "..."
        print(f"  {k} = {v}")
