"""M2 回归（2026-08-16）：实盘推理自动时序集成（auto_ensemble_k）。

显式 ml.ensemble 列表为空且 auto_ensemble_k>1 时，MlStage 取最近 K 个
同 regime 注册模型（过滤 retired）rank-平均；不足 2 个时保持单模型。
平滑重训方差（相邻重训 IC 0.055↔0.117 跳动）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aiq.ml.lgb_model import train

_PARAMS = {"n_estimators": 12, "learning_rate": 0.1, "num_leaves": 4,
           "min_child_samples": 5, "seed": 42}


def _compat_metrics_json() -> str:
    """2026-10-27（Codex 验收 §二.1）：缺口径字段**不再自动放行**，
    fixture 必须提供完整字段，否则集成会正确地拒绝这些假模型。"""
    import json as _j
    try:
        from aiq.features.pipeline import FEATURE_CONTRACT_VERSION as _v
        _cv = str(_v)
    except Exception:  # noqa: BLE001
        _cv = "2026-10-26"
    return _j.dumps({"ic_valid": 0.05, "degenerate": False,
                     "data_version": "v1", "label_h": 20,
                     "label_mode": "forward",
                     # 2026-10-27（Codex P1-6）：目标语义已入兼容检查，
                     # fixture 必须与 ctx.cfg 的默认一致
                     "fit_labels": "continuous",
                     "label_industry_neutral": False,
                     "feature_contract_version": _cv})



def _mini_model(tmp_path, seed: int):
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.bdate_range("2024-01-02", periods=20).strftime("%Y-%m-%d"):
        for i in range(20):
            x = rng.normal(0, 1)
            rows.append({"date": d, "symbol": f"S{i:02d}", "f_ret_1": x,
                         "ret_fwd_excess": x + rng.normal(0, 0.1), "y_buy": 0.0})
    df = pd.DataFrame(rows)
    return train(df, df, dict(_PARAMS, seed=seed), f"m{seed}", tmp_path,
                 use_ranker=False)


def _ctx(store, tmp_path, k: int, features):
    from datetime import datetime
    from aiq.pipeline.stages._shared import CycleContext
    return CycleContext(
        cfg={"paths": {"data_dir": str(tmp_path)},
             "ml": {"ensemble": [], "auto_ensemble_k": k},
             "llm": {"deep_dive_top_n": 5}},
        store=store, provider=None, now=datetime(2026, 8, 14, 14, 0),
        cycle_id="c_test", dry_run=True, force=True,
        prog=lambda *a, **k_: None, features=features)


def _register(store, version, path, trained_at, regime=None, status=None):
    store.execute(
        "INSERT INTO model_registry(model_version, kind, path, trained_at, "
        "params_json, metrics_json, train_end_date, regime, status, profile) "
        "VALUES(?,?,?,?,?,?,?,?,?,?)",
        (version, "lgb", path, trained_at, "{}",
         _compat_metrics_json(), "2026-08-01",
         regime, status, "legacy"))


def test_auto_ensemble_uses_latest_k_models(store, tmp_path):
    art1 = _mini_model(tmp_path, 1)
    art2 = _mini_model(tmp_path, 2)
    art3 = _mini_model(tmp_path, 3)
    _register(store, "lgb_a", art1.path, "2026-08-01T00:00:00")
    _register(store, "lgb_b", art2.path, "2026-08-05T00:00:00")
    _register(store, "lgb_c", art3.path, "2026-08-10T00:00:00")

    feats = pd.DataFrame([{"symbol": f"S{i:02d}", "date": "2026-08-14",
                           "f_ret_1": float(i) / 20} for i in range(20)])
    ctx = _ctx(store, tmp_path, k=3, features=feats)

    from aiq.pipeline.stages.ml import MlStage
    MlStage().run(ctx)

    # 单模型逐个打分 vs 集成打分：集成结果应不同于任一单模型（rank-平均生效）
    from aiq.ml.lgb_model import predict
    single_c = predict(art3.path, feats)
    assert ctx.model_version == "lgb_c"      # 版本仍记录最新
    assert len(ctx.predictions) == 20
    _int = np.array([ctx.predictions[f"S{i:02d}"] for i in range(20)])
    _one = single_c.reindex(feats.index).to_numpy()
    assert not np.allclose(_int, _one)       # 三模型平均 ≠ 最新单模型
    assert ctx.top_ensured                    # 深度池接线未破坏


def test_auto_ensemble_falls_back_to_single(store, tmp_path):
    art1 = _mini_model(tmp_path, 7)
    _register(store, "lgb_only", art1.path, "2026-08-01T00:00:00")
    feats = pd.DataFrame([{"symbol": f"S{i:02d}", "date": "2026-08-14",
                           "f_ret_1": 0.01 * i} for i in range(20)])
    ctx = _ctx(store, tmp_path, k=3, features=feats)

    from aiq.pipeline.stages.ml import MlStage
    MlStage().run(ctx)
    assert ctx.model_version == "lgb_only"
    assert len(ctx.predictions) == 20


def test_auto_ensemble_excludes_retired(store, tmp_path):
    art1 = _mini_model(tmp_path, 11)
    art2 = _mini_model(tmp_path, 12)
    _register(store, "lgb_retired", art1.path, "2026-08-10T00:00:00",
              status="retired")
    _register(store, "lgb_active", art2.path, "2026-08-01T00:00:00")
    feats = pd.DataFrame([{"symbol": f"S{i:02d}", "date": "2026-08-14",
                           "f_ret_1": 0.01 * i} for i in range(20)])
    ctx = _ctx(store, tmp_path, k=3, features=feats)

    from aiq.pipeline.stages.ml import MlStage
    MlStage().run(ctx)
    # 唯一可用模型是 active 的那个（retired 不参与集成/选择）
    assert ctx.model_version == "lgb_active"
