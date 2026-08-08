"""RL 训练数据构造测试（P1-1）：逐日动态候选池。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.train_rl import _build_daily_pool


def _pool_inputs():
    """3 个交易日 × 4 只股票：分数 A>B>C>D，价格逐日递增。"""
    dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    score_by_date = {
        "2024-01-02": {"A": 0.9, "B": 0.7, "C": 0.5, "D": 0.3},
        "2024-01-03": {"A": 0.8, "B": 0.6, "C": 0.4, "D": 0.2},
    }
    closes = {s: {dates[0]: 10.0, dates[1]: 11.0, dates[2]: 12.0}
              for s in ["A", "B", "C", "D"]}
    return score_by_date, dates, closes


def test_daily_top_n_pool():
    """每日只取评分前 top_n 只股票，收益 = log(次收/今收)。"""
    score_by_date, dates, closes = _pool_inputs()
    returns, scores, market = _build_daily_pool(score_by_date, dates, closes, top_n=2)
    assert returns.shape == (2, 2)              # (T-1, n)
    assert scores.shape == (2, 2)
    # 收益：价格 10 → 11 → 12
    np.testing.assert_allclose(returns[0], np.log(11.0 / 10.0), rtol=1e-5)
    np.testing.assert_allclose(returns[1], np.log(12.0 / 11.0), rtol=1e-5)
    # 评分已归一化到 [0,1]，且高分股排位靠前
    assert scores[0, 0] > scores[0, 1]
    assert scores.max() <= 1.0 and scores.min() >= 0.0
    # market = 当日池内平均收益
    np.testing.assert_allclose(market, returns.mean(axis=1), rtol=1e-6)


def test_scores_normalized_by_rank():
    """评分按日横截面百分位归一化（与推理侧 rank_normalize 一致）。"""
    score_by_date, dates, closes = _pool_inputs()
    _, scores, _ = _build_daily_pool(score_by_date, dates, closes, top_n=4)
    # 4 只全进池：最高分归一化=1.0，最低=0.0，等间隔
    np.testing.assert_allclose(scores[0], [1.0, 2 / 3, 1 / 3, 0.0], rtol=1e-6)


# ---------------- OOS 评分窗口（P1-2） ----------------

def test_rl_oos_start(store):
    """OOS 起点 = 训练集最后一个含标签交易日（end 往前第 h+1 个交易日）次日。"""
    from aiq.pipeline.train import _rl_oos_start
    dates = pd.bdate_range("2024-01-02", periods=30).strftime("%Y-%m-%d").tolist()
    rows = [{"symbol": "600519", "trade_date": d, "open": 10.0, "high": 10.0,
             "low": 10.0, "close": 10.0, "volume": 1000, "amount": None,
             "limit_up": 11.0, "limit_down": 9.0, "suspended": 0} for d in dates]
    store.upsert_bars(rows, "v1")
    # end=2024-01-12（第 9 个交易日），label_h=5 → 有效标签截止第 5 日（01-05），起点 01-08
    assert _rl_oos_start(store, "2024-01-12", 5) == "2024-01-08"
    # 数据不足（end 前不足 label_h+1 个交易日）→ None
    assert _rl_oos_start(store, "2024-01-05", 5) is None
