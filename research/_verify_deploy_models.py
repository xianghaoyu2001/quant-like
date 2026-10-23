# -*- coding: utf-8 -*-
"""部署验证：明天的周期会用哪个模型？文件可加载？列集与推理路径匹配？

走的是**生产代码路径**（pipeline.stages.ml.latest_model_for + lgb_model.predict），
不是手工查库——这样才能发现"注册了但推理取不到"这类问题。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore
from aiq.ml.registry import resolve_model_path
from aiq.profiles import profile_names

cfg = load_config()
store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])

from aiq.pipeline.stages.ml import latest_model_for  # noqa: E402
from aiq.ml.lgb_model import feature_columns  # noqa: E402

for pf in profile_names(cfg):
    rec = latest_model_for(store, None, pf)
    if not rec:
        print(f"轨 {pf}: ✗ 推理取不到模型")
        continue
    p = resolve_model_path(rec.get("path"), cfg["paths"]["data_dir"])
    ok = bool(p) and Path(p).exists()
    print(f"轨 {pf}: {rec['model_version']}  file={'OK' if ok else '缺失'}  {p}")
    if not ok:
        continue

    import joblib
    art = joblib.load(p)
    cols = list(art["cols"])
    model = art.get("lgb_model") or art.get("model")
    print(f"   特征数 {len(cols)}  类型 {type(model).__name__}"
          f"  文件 {Path(p).stat().st_size // 1024}KB")
    m = art.get("metrics") or {}
    print(f"   ic_test={m.get('ic_test')}  train_end={m.get('train_end_date')}"
          f"  label_transform={m.get('label_transform')}")
    # 用真实特征列名构造一行哑数据，确认 predict 能吃该列集
    frame = pd.DataFrame([{c: np.nan for c in cols}])
    for c in cols[:5]:
        frame.loc[0, c] = 0.0
    try:
        pred = model.predict(frame[cols])
        print(f"   哑数据 predict OK → {float(np.ravel(pred)[0]):.6f}")
    except Exception as e:  # noqa: BLE001
        print(f"   ✗ predict 失败: {type(e).__name__}: {e}")
