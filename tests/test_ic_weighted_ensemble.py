"""M3 回归（2026-08-21）：IC 加权时序集成。

ml.ensemble_weighting=ic 时按集成成员近期已实现 OOS 截面 rank IC 正向加权
（registry.recent_ic_weights）；历史不足/异常自动回退等权，绝不崩周期。
_weighted_rank_avg 纯函数的数学性质单独验证。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from aiq.ml.lgb_model import _weighted_rank_avg


# ---------------------------------------------------------------- 纯函数 ----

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



def test_weighted_rank_avg_none_equals_explicit_equal():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = np.array([4.0, 3.0, 2.0, 1.0])
    out_none = _weighted_rank_avg([a, b], None)
    out_eq = _weighted_rank_avg([a, b], [0.5, 0.5])
    assert np.allclose(out_none, out_eq)
    # rank(a)/4=[.25,.5,.75,1]，rank(b)/4=[1,.75,.5,.25] → 均值恒 0.625
    assert np.allclose(out_none, 0.625)


def test_weighted_rank_avg_full_weight_picks_member():
    a = np.array([10.0, 20.0, 30.0, 40.0])
    b = np.array([40.0, 30.0, 20.0, 10.0])
    out = _weighted_rank_avg([a, b], [1.0, 0.0])  # 0 权重被 clip 保留
    assert np.allclose(out, rankdata(a) / 4)


def test_weighted_rank_avg_bad_weights_fallback_equal():
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([3.0, 2.0, 1.0])
    out_bad = _weighted_rank_avg([a, b], [-1.0, float("nan")])
    out_eq = _weighted_rank_avg([a, b], None)
    assert np.allclose(out_bad, out_eq)


# ---------------------------------------------------- recent_ic_weights ----

def _seed_bars(store, syms, n_days=31):
    """随机游走收盘价入库（列结构与 conftest.synth_bars 一致）。"""
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2026-07-01", periods=n_days).strftime("%Y-%m-%d")
    closes = {}
    for s in syms:
        p = 100 * np.cumprod(1 + rng.normal(0, 0.02, n_days))
        closes[s] = pd.Series(p, index=dates)
        df = pd.DataFrame({
            "symbol": s, "trade_date": dates,
            "open": p * 0.999, "high": p * 1.01, "low": p * 0.99,
            "close": p, "volume": np.full(n_days, 1e6), "amount": None,
            "limit_up": p * 1.1, "limit_down": p * 0.9, "suspended": 0,
        })
        store.upsert_bars(df.to_dict("records"), "v1")
    return dates, closes


def test_recent_ic_weights_prefers_accurate_model(store):
    from aiq.ml.registry import recent_ic_weights

    syms = [f"S{i:02d}" for i in range(12)]
    dates, closes = _seed_bars(store, syms)
    pred_dates = dates[:15]                      # 15 个预测日 ≥ min_days
    horizon = 5

    # 已实现前向收益（t+5 收盘 / t 收盘 - 1）
    fwd = {}
    for s in syms:
        c = closes[s]
        for d in pred_dates:
            i = list(closes[s].index).index(d)
            fwd[(s, d)] = c.iloc[i + horizon] / c.iloc[i] - 1.0

    rng = np.random.default_rng(5)
    for version, sign in (("lgb_good", 1.0), ("lgb_bad", -1.0)):
        rows = []
        for d in pred_dates:
            for s in syms:
                rows.append({"symbol": s, "date": d, "prob_buy": None,
                             "score": float(sign * fwd[(s, d)]
                                            + rng.normal(0, 1e-4)),
                             "rank": 0})
        store.save_prediction(rows, model_version=version,
                              ts="2026-08-21T10:00:00")

    w = recent_ic_weights(store, ["lgb_good", "lgb_bad"])
    assert set(w) == {"lgb_good", "lgb_bad"}
    assert abs(sum(w.values()) - 1.0) < 1e-9
    assert all(v > 0 for v in w.values())
    assert w["lgb_good"] > w["lgb_bad"]          # 高 IC 成员权重更高
    assert w["lgb_bad"] <= 0.05                  # 负 IC 被压到 eps 地板附近


def test_recent_ic_weights_empty_history(store):
    from aiq.ml.registry import recent_ic_weights
    assert recent_ic_weights(store, ["lgb_a", "lgb_b"]) == {}


# ------------------------------------------------------- MlStage 集成 ----

def _mini_model(tmp_path, seed: int):
    from aiq.ml.lgb_model import train
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.bdate_range("2024-01-02", periods=20).strftime("%Y-%m-%d"):
        for i in range(20):
            x = rng.normal(0, 1)
            rows.append({"date": d, "symbol": f"S{i:02d}", "f_ret_1": x,
                         "ret_fwd_excess": x + rng.normal(0, 0.1), "y_buy": 0.0})
    df = pd.DataFrame(rows)
    return train(df, df, {"n_estimators": 12, "learning_rate": 0.1,
                          "num_leaves": 4, "min_child_samples": 5,
                          "seed": seed}, f"m{seed}", tmp_path, use_ranker=False)


def _register(store, version, path, trained_at):
    store.execute(
        "INSERT INTO model_registry(model_version, kind, path, trained_at, "
        "params_json, metrics_json, train_end_date, regime, status, profile) "
        "VALUES(?,?,?,?,?,?,?,?,?,?)",
        (version, "lgb", path, trained_at, "{}",
         _compat_metrics_json(), "2026-08-01", None, None, "legacy"))


def _run_ml_stage(store, tmp_path, weighting):
    from datetime import datetime
    from aiq.pipeline.stages._shared import CycleContext
    art1 = _mini_model(tmp_path, 21)
    art2 = _mini_model(tmp_path, 22)
    _register(store, "lgb_old", art1.path, "2026-08-01T00:00:00")
    _register(store, "lgb_new", art2.path, "2026-08-10T00:00:00")
    feats = pd.DataFrame([{"symbol": f"S{i:02d}", "date": "2026-08-14",
                           "f_ret_1": float(i) / 20} for i in range(20)])
    ctx = CycleContext(
        cfg={"paths": {"data_dir": str(tmp_path)},
             "ml": {"ensemble": [], "auto_ensemble_k": 2,
                    "ensemble_weighting": weighting},
             "llm": {"deep_dive_top_n": 5}},
        store=store, provider=None, now=datetime(2026, 8, 14, 14, 0),
        cycle_id="c_test", dry_run=True, force=True,
        prog=lambda *a, **k_: None, features=feats)
    from aiq.pipeline.stages.ml import MlStage
    MlStage().run(ctx)
    return ctx


def test_mlstage_ic_mode_empty_history_falls_back(store, tmp_path):
    """ic 模式 + 无预测历史 → 回退等权，周期正常完成不崩。"""
    ctx = _run_ml_stage(store, tmp_path, "ic")
    assert ctx.model_version == "lgb_new"
    assert len(ctx.predictions) == 20


def test_mlstage_ic_mode_with_history_completes(store, tmp_path, caplog):
    """ic 模式 + 有预测历史 → 加权路径真实执行（日志含 IC 加权集成）。"""
    syms = [f"S{i:02d}" for i in range(20)]
    dates, closes = _seed_bars(store, syms)
    horizon = 5
    fwd = {}
    for s in syms:
        c = closes[s]
        idx = list(c.index)
        for d in dates[:15]:
            i = idx.index(d)
            fwd[(s, d)] = c.iloc[i + horizon] / c.iloc[i] - 1.0
    rng = np.random.default_rng(7)
    for version, sign in (("lgb_old", 1.0), ("lgb_new", -1.0)):
        rows = [{"symbol": s, "date": d, "prob_buy": None,
                 "score": float(sign * fwd[(s, d)] + rng.normal(0, 1e-4)),
                 "rank": 0}
                for d in dates[:15] for s in syms]
        store.save_prediction(rows, model_version=version,
                              ts="2026-08-13T10:00:00")
    import logging
    with caplog.at_level(logging.INFO):
        ctx = _run_ml_stage(store, tmp_path, "ic")
    assert len(ctx.predictions) == 20
    assert ctx.top_ensured                        # 深度池接线未破坏
    assert "IC 加权集成" in caplog.text           # 未静默回退等权
