# -*- coding: utf-8 -*-
"""读模型 artifact 的实际特征列表：确认 f_cs_*（逐日截面秩）是否入模。"""
import json
import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.data.sqlite_store import SqliteStore
from aiq.ml.registry import resolve_model_path

s = SqliteStore(Path(r"E:\aiq-portable\data\aiq.db"))
for mv in ("lgb_20261023_170902_star", "20261023_053247_main"):
    r = s.query_one("SELECT path, params_json FROM model_registry WHERE model_version=?", (mv,))
    if not r:
        print(f"{mv}: 不存在"); continue
    p = resolve_model_path(r["path"], r"E:\aiq-portable\data")
    print(f"\n===== {mv}\n  路径: {p}")
    try:
        art = joblib.load(p)
    except Exception as e:  # noqa: BLE001
        print("  加载失败:", e); continue
    cols = None
    for k in ("features", "feat_cols", "columns", "cols", "feature_names"):
        v = art.get(k) if isinstance(art, dict) else getattr(art, k, None)
        if v is not None:
            cols = list(v); print(f"  列名字段: {k}"); break
    if cols is None:
        m = art.get("lgb_model") if isinstance(art, dict) else None
        if m is not None and hasattr(m, "feature_name_"):
            cols = list(m.feature_name_); print("  列名取自 lgb_model.feature_name_")
    if cols is None:
        print("  !! 无法取到列名，artifact keys:", list(art.keys())[:20] if isinstance(art, dict) else type(art))
        continue
    print(f"  特征数: {len(cols)}")
    cs = [c for c in cols if c.startswith("f_cs_")]
    print(f"  f_cs_* 入模: {len(cs)}  ← 逐日截面秩")
    fam = {}
    for c in cols:
        k = "_".join(c.split("_")[:2])
        fam[k] = fam.get(k, 0) + 1
    print("  因子族:", dict(sorted(fam.items(), key=lambda x: -x[1])[:14]))
    print("  非 f_ 前缀列:", [c for c in cols if not c.startswith("f_")][:12])
