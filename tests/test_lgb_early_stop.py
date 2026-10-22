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


def test_heldout_test_segment_never_influences_training(tmp_path):
    """P0-2（2026-10-22）：test_df 只报一次指标，不参与早停/选树数。

    同一份 train/valid、同一 seed：加不加 test_df，best_iteration 与 ic_valid
    必须逐值一致（证明 test 段在训练/早停中完全不可见）；差别只在新增的
    ic_test/icir_test/test_days 三个诚实样本外键。
    """
    df = _frame(3)
    tr, va, te = df.iloc[:480].copy(), df.iloc[480:560].copy(), df.iloc[560:].copy()
    params = {"n_estimators": 60, "learning_rate": 0.05, "num_leaves": 8,
              "min_child_samples": 5, "early_stopping_rounds": 8, "seed": 42}
    a = train(tr, va, dict(params), "no_test", tmp_path, use_ranker=False)
    b = train(tr, va, dict(params), "with_test", tmp_path, use_ranker=False,
              test_df=te)
    assert a.metrics["best_iteration"] == b.metrics["best_iteration"]
    assert a.metrics["ic_valid"] == b.metrics["ic_valid"]
    assert a.metrics["ic_days"] == b.metrics["ic_days"]
    # 无 test 段：显式 None + 协议标记（不再冒充"OOS"）
    assert a.metrics["ic_test"] is None
    assert a.metrics["icir_test"] is None
    assert a.metrics["test_days"] is None
    assert a.metrics["eval_protocol"] == "valid_only"
    # 有 test 段：诚实样本外指标齐全
    assert b.metrics["eval_protocol"] == "terminal_holdout"
    assert b.metrics["ic_test"] is not None
    assert int(b.metrics["test_days"]) == int(te["date"].nunique())
