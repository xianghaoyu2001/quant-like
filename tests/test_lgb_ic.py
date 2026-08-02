"""验证集 IC/ICIR 与退化守卫测试（P1-5）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aiq.ml.lgb_model import train


def _frame(seed: int, flip: bool = False) -> pd.DataFrame:
    """3 日 × 30 只：特征 x 与目标 y 正相关（flip=True 时负相关）。"""
    rng = np.random.default_rng(seed)
    rows = []
    for d in ["2024-01-02", "2024-01-03", "2024-01-04"]:
        for i in range(30):
            x = rng.normal(0, 1)
            y = x * (1.0 if not flip else -1.0) + rng.normal(0, 0.1)
            rows.append({"date": d, "symbol": f"S{i}", "f_ret_1": x,
                         "f_vol": rng.normal(0, 1),
                         "ret_fwd_excess": y, "y_buy": 0.0})
    return pd.DataFrame(rows)


_PARAMS = {"n_estimators": 20, "learning_rate": 0.1, "num_leaves": 4,
           "min_child_samples": 5, "seed": 42}


def test_metrics_include_valid_ic(tmp_path):
    art = train(_frame(1), _frame(2), _PARAMS, "m1", tmp_path, use_ranker=False)
    assert art.metrics["ic_valid"] > 0.5
    assert art.metrics["icir_valid"] > 0.5
    assert art.metrics["ic_days"] == 3
    assert art.metrics["degenerate"] is False


def test_negative_ic_marks_degenerate(tmp_path):
    """验证集 IC ≤ 0（预测方向反转）时标记退化，拒绝注册。"""
    art = train(_frame(3), _frame(4, flip=True), _PARAMS, "m2", tmp_path,
                use_ranker=False)
    assert art.metrics["ic_valid"] < 0
    assert art.metrics["degenerate"] is True


def _long_frame(seed: int) -> pd.DataFrame:
    """60 日 × 30 只（含 board 列），供 walk-forward 切分。"""
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.bdate_range("2024-01-02", periods=60).strftime("%Y-%m-%d"):
        for i in range(30):
            x = rng.normal(0, 1)
            rows.append({"date": d, "symbol": f"S{i}", "board": "main",
                         "f_ret_1": x, "f_vol": rng.normal(0, 1),
                         "ret_fwd_excess": x + rng.normal(0, 0.1), "y_buy": 0.0})
    return pd.DataFrame(rows)


def test_walk_forward_metrics(tmp_path):
    """Purged 时序 walk-forward 返回多折 OOS IC 汇总。"""
    from aiq.pipeline.train import _walk_forward_metrics
    report = _walk_forward_metrics(_long_frame(1), _PARAMS, 5, tmp_path, folds=3)
    assert report is not None
    assert report["folds"] >= 1
    assert report["ic_mean"] > 0
    assert report["icir_mean"] is not None
