# -*- coding: utf-8 -*-
"""M6b 二分类目标生产路径端到端测试。

覆盖：binary_median 模式产物标记/分类器类型/概率打分值域；
continuous 默认行为不变；与 use_ranker 组合的守卫。
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
from lightgbm.sklearn import LGBMClassifier

from aiq.ml.lgb_model import predict, train

_PARAMS = {"n_estimators": 40, "learning_rate": 0.05, "num_leaves": 8,
           "min_child_samples": 5, "seed": 7}


def _frames(seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=40).strftime("%Y-%m-%d")
    rows = []
    for d in dates:
        for i in range(20):
            x = float(rng.normal())
            rows.append({"date": d, "symbol": f"S{i:02d}", "f_ret_1": x,
                         "ret_fwd_excess": x * 0.5 + float(rng.normal(0, 0.05)),
                         "y_buy": 0.0})
    return pd.DataFrame(rows)


def test_binary_mode_produces_classifier_and_probability_scores(tmp_path):
    df = _frames()
    art = train(df.copy(), df.copy(), dict(_PARAMS), "bintest", tmp_path,
                use_ranker=False, fit_labels="binary_median")
    rt = joblib.load(art.path)
    assert rt.get("fit_labels") == "binary_median"
    assert isinstance(rt["model"], LGBMClassifier)

    feats = df[["date", "symbol", "f_ret_1"]]
    scores = predict(art.path, feats)
    assert len(scores) == len(feats)
    s = pd.Series(scores).astype(float)
    assert s.between(0, 1).all()


def test_binary_mode_multi_seed_scoring(tmp_path):
    """回归覆盖：binary 模式 + 多 seed 集成的打分一致性。

    两个历史坑锁死：①seed 循环调用旧名 _score 致 NameError（bt_new7 实证）
    ②_load_runtime 装配时丢弃 fit_labels 键致 proba 分支永不触发。
    """
    from aiq.ml.lgb_model import _load_runtime

    df = _frames()
    art = train(df.copy(), df.copy(),
                dict(_PARAMS), "binseed", tmp_path,
                use_ranker=False, fit_labels="binary_median", n_seeds=2)
    raw = joblib.load(art.path)
    assert raw.get("fit_labels") == "binary_median"

    rt = _load_runtime(art.path)                      # 与生产 predict 同一装配路径
    assert rt.get("fit_labels") == "binary_median"    # 键透传不丢失
    assert len(rt["seed_models"]) >= 1                # 分离 seed 文件已装配

    feats = df[["date", "symbol", "f_ret_1"]]
    scores = predict(art.path, feats)
    assert len(scores) == len(feats)
    s = pd.Series(scores).astype(float)
    assert s.between(0, 1).all()
    assert np.isfinite(s).all()
    assert np.isfinite(s).all()


def test_continuous_default_marks_and_scores_normally(tmp_path):
    df = _frames()
    art = train(df.copy(), df.copy(), dict(_PARAMS), "conttest", tmp_path,
                use_ranker=False)
    rt = joblib.load(art.path)
    assert rt.get("fit_labels") == "continuous"
    feats = df[["date", "symbol", "f_ret_1"]]
    scores = predict(art.path, feats)
    assert np.isfinite(pd.Series(scores).astype(float)).all()


def test_binary_with_ranker_raises(tmp_path):
    df = _frames()
    with pytest.raises(ValueError, match="use_ranker"):
        train(df.copy(), df.copy(), dict(_PARAMS), "badcombo", tmp_path,
              use_ranker=True, fit_labels="binary_median",
              groups_train=[len(df)], groups_valid=[len(df)],
              rank_target_col=None, target_col="ret_fwd_excess")
