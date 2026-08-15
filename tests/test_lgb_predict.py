"""predict() 推理回归测试（P0 修复：防 NameError 断层回归）。

历史事故：predict() 直接引用 cols/scaler/fillers/model 四个未定义名，
每次推理都抛 NameError——训练可跑、服务端（周期/回测/回放/评估）全挂，
而 CI 只测 train() 不测 predict()，全绿即死。本测试把"训练→推理"整条链路焊死。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aiq.ml.lgb_model import predict, predict_ensemble, train


def _frame(seed: int) -> pd.DataFrame:
    """5 日 × 40 只：特征 x 与目标 ret_fwd_excess 正相关。"""
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.bdate_range("2024-01-02", periods=5).strftime("%Y-%m-%d"):
        for i in range(40):
            x = rng.normal(0, 1)
            rows.append({
                "date": d, "symbol": f"{600000 + i:06d}",
                "f_ret_1": x, "f_vol": rng.normal(0, 1),
                "ret_fwd_excess": x + rng.normal(0, 0.1),
                "y_buy": float(x > 0.0),
            })
    return pd.DataFrame(rows)


_PARAMS = {"n_estimators": 30, "learning_rate": 0.1, "num_leaves": 4,
           "min_child_samples": 5, "seed": 42}


def _train_model(tmp_path):
    art = train(_frame(1), _frame(2), dict(_PARAMS), "m_predict", tmp_path,
                use_ranker=False)
    assert not art.metrics.get("degenerate"), "测试模型不应退化"
    return art


def test_predict_returns_aligned_finite_scores(tmp_path):
    """训练→推理：predict 不抛 NameError，输出与输入 index 对齐且非退化。"""
    art = _train_model(tmp_path)
    feats = _frame(3).drop(columns=["ret_fwd_excess", "y_buy"])
    pred = predict(art.path, feats)
    assert isinstance(pred, pd.Series)
    assert len(pred) == len(feats)
    assert pred.index.equals(feats.index)
    assert pred.notna().all()
    assert np.isfinite(pred.astype(float)).all()
    assert pred.astype(float).std() > 1e-9  # 非退化（不是常数输出）


def test_predict_missing_column_fills_not_crashes(tmp_path):
    """缺失特征列（缩放到训练填充值补全）路径不崩。"""
    art = _train_model(tmp_path)
    feats = _frame(4).drop(columns=["ret_fwd_excess", "y_buy", "f_vol"])
    pred = predict(art.path, feats)
    assert len(pred) == len(feats)
    assert pred.notna().all()


def test_predict_ensemble_single_model(tmp_path):
    """单模型集成路径（predict_ensemble 直接走 predict）。"""
    art = _train_model(tmp_path)
    feats = _frame(5).drop(columns=["ret_fwd_excess", "y_buy"])
    out = predict_ensemble([art.path], feats)
    assert isinstance(out, pd.Series)
    assert len(out) == len(feats)
    assert out.notna().all()
