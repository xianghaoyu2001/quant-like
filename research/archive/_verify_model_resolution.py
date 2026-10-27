# -*- coding: utf-8 -*-
"""Verify the ML stage resolves per-track models (read-only, no cycle run)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore
from aiq.ml import registry
from aiq.pipeline.stages.ml import latest_model_for
from aiq.profiles import profile_names

cfg = load_config()
store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])

print("== 推理路径解析（模拟 MlStage）")
for pf in profile_names(cfg):
    for regime in (None, "bull", "bear"):
        m = latest_model_for(store, regime, pf)
        ver = m["model_version"] if m else None
        path = registry.resolve_model_path(m["path"], cfg["paths"]["data_dir"]) if m else None
        exists = Path(path).exists() if path else False
        print(f"  轨={pf:5s} regime={str(regime):5s} -> {str(ver):26s} file_exists={exists}")

print("\n== 期望：中性市（regime=None）必须命中各轨专属模型")
for pf in profile_names(cfg):
    m = latest_model_for(store, None, pf)
    ok = m and m.get("profile") == pf
    print(f"  {pf}: {'OK' if ok else 'FAIL'} -> {m['model_version'] if m else None}")

print("\n== 特征列数对比（缓存基础层 vs 模型需要）")
import joblib
from aiq.ml.lgb_model import _load_runtime
for pf in profile_names(cfg):
    m = latest_model_for(store, None, pf)
    if not m:
        continue
    p = registry.resolve_model_path(m["path"], cfg["paths"]["data_dir"])
    rt = _load_runtime(p)
    print(f"  {pf}: 模型需要 {len(rt['cols'])} 列, fit_labels={rt['fit_labels']}, "
          f"n_seeds={rt['n_seeds']}, cat_cols={rt['cat_cols']}")
