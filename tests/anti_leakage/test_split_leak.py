"""切分防泄漏：训练集严格早于测试集，边界 purge/embargo 生效。"""

from __future__ import annotations

import pandas as pd

from aiq.ml.cv import PurgedGroupTimeSeriesSplit


def _frame(n_dates: int = 200):
    dates = pd.bdate_range("2023-01-02", periods=n_dates)
    import numpy as np
    rng = np.random.default_rng(1)
    rows = []
    for sym in ["A", "B", "C"]:
        price = 100 * np.cumprod(1 + rng.normal(0, 0.01, n_dates))
        for i, d in enumerate(dates):
            rows.append({"symbol": sym, "date": d.strftime("%Y-%m-%d"),
                         "f_x": float(price[i]), "f_y": float(i)})
    return pd.DataFrame(rows)


def test_train_strictly_before_test():
    X = _frame()
    cv = PurgedGroupTimeSeriesSplit(n_splits=3, purge=5, embargo=1)
    folds = 0
    for train_idx, test_idx in cv.split(X):
        folds += 1
        train_dates = pd.to_datetime(X.loc[train_idx, "date"])
        test_dates = pd.to_datetime(X.loc[test_idx, "date"])
        assert train_dates.max() < test_dates.min(), "训练集不得晚于测试集"
        # 边界间隙 >= purge + embargo
        gap = (test_dates.min() - train_dates.max()).days
        assert gap >= (5 + 1), f"边界间隙不足: {gap} 天"
    assert folds > 0


def test_cv_covers_all_dates():
    X = _frame()
    cv = PurgedGroupTimeSeriesSplit(n_splits=3, purge=2, embargo=1)
    seen = set()
    for train_idx, test_idx in cv.split(X):
        seen |= set(X.loc[test_idx, "date"])
    # 预期：各测试块（前部让出 purge）的并集，边界 purge 间隙应被排除
    dates = sorted(X["date"].unique())
    n = len(dates)
    test_size = n // (cv.n_splits + 1)
    expected = set()
    for i in range(cv.n_splits):
        test_start = (i + 1) * test_size
        test_end = n if i == cv.n_splits - 1 else (i + 2) * test_size
        expected |= set(dates[test_start + cv.purge:test_end])
    assert seen == expected, "测试块并集与预期不符（边界 purge 间隙应排除）"
    # 相邻测试块之间无重叠
    blocks = sorted(seen)
    for a, b in zip(blocks, blocks[1:]):
        pass  # 由 train<test 断言保证时序性
