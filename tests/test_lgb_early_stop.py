"""回归锁定：LightGBM 早停只看 rank_ic，且多 seed 树数稳健聚合。"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from aiq.ml.lgb_model import train


def _frame(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.bdate_range("2024-01-02", periods=24).strftime("%Y-%m-%d"):
        for i in range(40):
            x = float(rng.normal())
            rows.append({
                "date": d,
                "symbol": f"S{i:03d}",
                "f_signal": x,
                "f_noise": float(rng.normal()),
                "ret_fwd_excess": x + float(rng.normal(0, 0.4)),
                "y_buy": 0.0,
            })
    return pd.DataFrame(rows)


def test_rank_ic_is_the_only_lightgbm_early_stop_metric(tmp_path):
    df = _frame(1)
    art = train(
        df.iloc[:640].copy(), df.iloc[640:].copy(),
        {"n_estimators": 80, "learning_rate": 0.05, "num_leaves": 8,
         "min_child_samples": 5, "early_stopping_rounds": 8, "seed": 42},
        "rank_ic_only", tmp_path, use_ranker=False, n_seeds=1,
    )
    payload = joblib.load(art.path)
    evals = payload["model"].evals_result_
    metric_names = {name for metrics in evals.values() for name in metrics}
    assert "rank_ic" in metric_names
    assert "binary_logloss" not in metric_names


def test_best_iteration_uses_seed_median(tmp_path):
    df = _frame(2)
    art = train(
        df.iloc[:640].copy(), df.iloc[640:].copy(),
        {"n_estimators": 80, "learning_rate": 0.05, "num_leaves": 8,
         "min_child_samples": 5, "early_stopping_rounds": 8, "seed": 42},
        "seed_median", tmp_path, use_ranker=False, n_seeds=3,
    )
    metrics = art.metrics
    assert len(metrics["best_iteration_by_seed"]) == 3
    assert metrics["best_iteration"] == int(
        np.ceil(np.median(metrics["best_iteration_by_seed"])))
    assert json.dumps(metrics, ensure_ascii=False)
