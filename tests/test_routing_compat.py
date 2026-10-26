# -*- coding: utf-8 -*-
"""P0-1 回归：模型入口检查必须覆盖**全部路由**（2026-10-27 联合验收）。

## Codex 独立复现的三条绕过路径

1. `_legacy` 在第 177 行使用、第 298 行才赋值 → `UnboundLocalError` 被
   `except` 吞成 warning → 回退检查实际未执行 → 仍预测最新 v2
2. bull/bear 子模型及其回退**完全跳过**兼容检查
3. 显式 `ml.ensemble` 列表只查 path，不调 `model_compat`

## 本测试锁定

用**真实 `MlStage.run`**（只替换最终预测函数以记录"用了哪个模型"，
不替换选模与兼容判断），构造"较旧的 v1 合格模型 + 较新的 v2 不合格模型"，
断言不合格模型**不会**被送进预测。

逐路由覆盖：普通/neutral、bull、显式 ensemble、自动集成不足。
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from aiq.ml.lgb_model import train

_PARAMS = {"n_estimators": 12, "learning_rate": 0.1, "num_leaves": 4,
           "min_child_samples": 5, "seed": 42}


def _cv() -> str:
    try:
        from aiq.features.pipeline import FEATURE_CONTRACT_VERSION as _v
        return str(_v)
    except Exception:  # noqa: BLE001
        return "2026-10-26"


def _metrics(dv: str = "v1", **over) -> str:
    m = {"ic_valid": 0.05, "degenerate": False,
         "data_version": dv, "label_h": 20, "label_mode": "forward",
         # 2026-10-27（Codex P1-6）：目标语义已入兼容检查
         "fit_labels": "continuous", "label_industry_neutral": False,
         "feature_contract_version": _cv()}
    m.update(over)
    return json.dumps(m)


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


def _register(store, version, path, trained_at, metrics_json,
              regime=None, status=None):
    store.execute(
        "INSERT INTO model_registry(model_version, kind, path, trained_at, "
        "params_json, metrics_json, train_end_date, regime, status) "
        "VALUES(?,?,?,?,?,?,?,?,?)",
        (version, "lgb", path, trained_at, "{}", metrics_json,
         "2026-08-01", regime, status))


def _ctx(store, tmp_path, features, *, k: int = 1, ensemble=None,
         strict: bool = True, regime_models: bool = False):
    from datetime import datetime

    from aiq.pipeline.stages._shared import CycleContext
    return CycleContext(
        cfg={"paths": {"data_dir": str(tmp_path)},
             "ml": {"ensemble": ensemble or [],
                    "auto_ensemble_k": k,
                    "strict_feature_contract": strict,
                    "regime_models": regime_models},
             "llm": {"deep_dive_top_n": 5}},
        store=store, provider=None, now=datetime(2026, 8, 14, 14, 0),
        cycle_id="c_test", dry_run=True, force=True,
        prog=lambda *a, **k_: None, features=features)


def _patch_predict(monkeypatch):
    """只替换最终预测函数，记录被使用的模型文件路径。"""
    used: list[str] = []

    def _fake_predict(model_path, feats):
        used.append(str(model_path))
        return pd.Series(np.linspace(0.9, 0.1, len(feats)),
                         index=feats.index)

    def _fake_ens(paths, feats, weights=None):
        used.extend(str(p) for p in paths)
        return pd.Series(np.linspace(0.9, 0.1, len(feats)),
                         index=feats.index)

    monkeypatch.setattr("aiq.ml.lgb_model.predict", _fake_predict)
    monkeypatch.setattr("aiq.ml.lgb_model.predict_ensemble", _fake_ens)
    # MlStage 在函数内 import，需同时替换已导入的名字
    monkeypatch.setattr("aiq.pipeline.stages.ml.lgb_predict", _fake_predict,
                        raising=False)
    monkeypatch.setattr("aiq.pipeline.stages.ml.predict_ensemble", _fake_ens,
                        raising=False)
    return used


def _features():
    return pd.DataFrame([{"symbol": f"S{i:02d}", "date": "2026-08-14",
                          "f_ret_1": float(i) / 20} for i in range(20)])


@pytest.fixture()
def two_models(store, tmp_path):
    """较旧的 v1 合格模型 + 较新的 v2 不合格模型。"""
    ok = _mini_model(tmp_path, 1)
    bad = _mini_model(tmp_path, 2)
    _register(store, "lgb_ok_v1", ok.path, "2026-08-01T00:00:00", _metrics("v1"))
    _register(store, "lgb_bad_v2", bad.path, "2026-08-10T00:00:00",
              _metrics("v2"))
    return {"ok": str(ok.path), "bad": str(bad.path)}


def _run(store, tmp_path, monkeypatch, **kw):
    used = _patch_predict(monkeypatch)
    from aiq.pipeline.stages.ml import MlStage
    feats = _features()
    ctx = _ctx(store, tmp_path, feats, **kw)
    try:
        MlStage().run(ctx)
        err = None
    except Exception as e:  # noqa: BLE001
        err = e
    return used, err


def test_neutral_single_rejects_incompatible(two_models, store, tmp_path,
                                             monkeypatch):
    """普通/neutral 单模型回退：不得使用 v2（P0-1 ①：_legacy 先用后赋值）。"""
    used, err = _run(store, tmp_path, monkeypatch, k=1, strict=True)
    _bad, _ok = two_models["bad"], two_models["ok"]
    assert not any(u == _bad for u in used), (
        f"v2 不合格模型被送进预测：{used}；异常={err}")
    assert any(u == _ok for u in used), (
        f"应回退到 v1 合格模型，实际：{used}；异常={err}")


def test_explicit_ensemble_rejects_incompatible(two_models, store, tmp_path,
                                                monkeypatch):
    """显式 ml.ensemble：不得使用 v2（P0-1 ③：只查 path 不走检查）。"""
    used, err = _run(store, tmp_path, monkeypatch, k=1, strict=True,
                     ensemble=["lgb_ok_v1", "lgb_bad_v2"])
    _bad, _ok = two_models["bad"], two_models["ok"]
    # 核心断言：不合格成员绝不能进预测
    assert not any(u == _bad for u in used), (
        f"显式 ensemble 把 v2 送进预测：{used}")
    # 验收标准（Codex 原文）："能选择合格模型**或明确拒绝**"——
    # 两者都算通过：要么只用 v1，要么明确拒绝（cycle 失败、无预测）。
    assert any(u == _ok for u in used) or err is not None or not used, (
        f"既没用 v1 也没明确拒绝：{used}；异常={err}")


def test_bull_branch_rejects_incompatible(store, tmp_path, monkeypatch):
    """bull/bear 子模型分支：不得使用 v2（P0-1 ②：该分支跳过检查）。"""
    ok = _mini_model(tmp_path, 1)
    bad = _mini_model(tmp_path, 2)
    _register(store, "lgb_ok_bull", ok.path, "2026-08-01T00:00:00",
              _metrics("v1"), regime="bull")
    _register(store, "lgb_bad_bull", bad.path, "2026-08-10T00:00:00",
              _metrics("v2"), regime="bull")
    used, err = _run(store, tmp_path, monkeypatch, k=1, strict=True,
                     regime_models=True)
    assert not any(u == str(bad.path) for u in used), (
        f"bull 分支把 v2 送进预测：{used}；异常={err}")


def test_auto_ensemble_insufficient_rejects_incompatible(store, tmp_path,
                                                         monkeypatch):
    """自动集成不足成员 → 回退单模型时也不得用 v2。"""
    ok = _mini_model(tmp_path, 1)
    bad = _mini_model(tmp_path, 2)
    _register(store, "lgb_ok2", ok.path, "2026-08-01T00:00:00", _metrics("v1"))
    _register(store, "lgb_bad2", bad.path, "2026-08-10T00:00:00",
              _metrics("v2"))
    used, err = _run(store, tmp_path, monkeypatch, k=3, strict=True)
    assert not any(u == str(bad.path) for u in used), (
        f"集成不足回退时用了 v2：{used}；异常={err}")
