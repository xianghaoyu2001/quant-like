# -*- coding: utf-8 -*-
"""部署就绪检查：走**生产代码路径**确认每个轨的模型可解析、可加载、可预测。

要点：推理必须用 `aiq.ml.lgb_model.predict`（它把 f_industry_code 按训练时的
category dtype + 显式 categories 重编码）。直接 `artifact["lgb_model"].predict()`
会因 dtype 校验报 "categorical_feature do not match"——那是**测试脚本的错**，
不是生产问题（这个误报浪费过一次排查时间）。
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore
from aiq.ml.lgb_model import predict as lgb_predict
from aiq.ml.registry import resolve_model_path
from aiq.pipeline.stages.ml import latest_model_for

cfg = load_config()
data_dir = Path(cfg["paths"]["data_dir"])
store = SqliteStore(data_dir / cfg["paths"]["db_file"])
cache = data_dir / "cache"

for pf in ("star", "main"):
    rec = latest_model_for(store, None, pf)
    if not rec:
        print(f"轨 {pf}: X 生产路径取不到模型")
        continue
    mv = rec["model_version"]
    path = resolve_model_path(rec.get("path"), data_dir)
    exists = bool(path) and Path(path).exists()
    m = json.loads(rec.get("metrics_json") or "{}")
    print(f"\n轨 {pf}: {mv}")
    print(f"  file={'OK' if exists else '缺失'}  {path}")
    print(f"  ic_test={m.get('ic_test')}  icir={m.get('icir_test')}  "
          f"特征数={m.get('n_features')}  train_end={rec.get('train_end_date')}")
    if not exists:
        continue
    panels = sorted(cache.glob(f"eval_panel_{pf}_100d*.pkl"))
    if not panels:
        print("  （无评估面板，跳过预测验证）")
        continue
    fr = joblib.load(panels[-1])["frame"]
    try:
        pred = lgb_predict(path, fr)
        arr = np.asarray(pred, dtype=float)
        print(f"  OK predict OK  n={arr.size:,}  "
              f"范围 [{np.nanmin(arr):+.5f}, {np.nanmax(arr):+.5f}]  "
              f"非空 {np.isfinite(arr).mean():.1%}")
    except Exception as e:
        print(f"  X predict 失败: {type(e).__name__}: {e}")
