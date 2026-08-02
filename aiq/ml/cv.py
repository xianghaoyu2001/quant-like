"""Purged Group Time Series Split。

严格时序切分：训练集早于验证集早于测试集；无随机 shuffle；
切分边界两侧各让出 purge 个交易日（与标签窗口对齐）+ embargo。
"""

from __future__ import annotations

from typing import Iterator

import pandas as pd


class PurgedGroupTimeSeriesSplit:
    def __init__(self, n_splits: int = 4, purge: int = 5, embargo: int = 1):
        self.n_splits = n_splits
        self.purge = purge
        self.embargo = embargo

    def split(self, X: pd.DataFrame, y=None, groups=None) -> Iterator[tuple]:
        """按 X['date'] 时间轴切分。yield (train_index, test_index)。"""
        dates = sorted(X["date"].unique())
        n = len(dates)
        if n <= (self.n_splits + 1) * (self.purge + self.embargo + 1):
            raise ValueError("样本时间长度不足以做切分")

        test_size = n // (self.n_splits + 1)
        for i in range(self.n_splits):
            # 测试集：连续的第 i 个时间块（前部 purge 掉 label 窗口）
            test_start = (i + 1) * test_size
            test_end = n if i == self.n_splits - 1 else (i + 2) * test_size
            # 训练集：测试块之前，边界后让出 purge+embargo
            train_end = test_start - (self.purge + self.embargo)
            train_dates = set(dates[:max(train_end, 1)])
            test_dates = set(dates[test_start + self.purge:test_end])
            train_idx = X.index[X["date"].isin(train_dates)]
            test_idx = X.index[X["date"].isin(test_dates)]
            if len(train_idx) == 0 or len(test_idx) == 0:
                continue
            yield train_idx, test_idx
