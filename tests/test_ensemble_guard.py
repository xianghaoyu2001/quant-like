"""2026-10-27 审计 D10：predict_ensemble 的 rank-normalize 是全局的，
多日帧喂进去会跨日混池 → 必须显式拒绝。"""

from __future__ import annotations

import pandas as pd
import pytest

from aiq.ml.lgb_model import predict_ensemble


def _features(n_dates: int) -> pd.DataFrame:
    rows = []
    for d in range(n_dates):
        for i in range(5):
            rows.append({"symbol": f"60000{i}", "date": f"2026-10-0{d + 1}"})
    return pd.DataFrame(rows)


def test_predict_ensemble_rejects_multi_date():
    with pytest.raises(ValueError, match="单决策日"):
        predict_ensemble(["a.joblib", "b.joblib"], _features(2))


def test_predict_ensemble_single_date_ok():
    """单决策日不触发守卫（会走到 predict，模型文件不存在 -> 抛别的错）。"""
    with pytest.raises(Exception) as ei:
        predict_ensemble(["nonexistent.joblib", "nonexistent2.joblib"], _features(1))
    assert "单决策日" not in str(ei.value)
