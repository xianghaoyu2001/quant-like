"""bars_bulk_map 取数窗口测试（2026-09-16 周期 OOM 根治回归）。

背景：原实现不传 start → load_bars_many 拉取**全部历史**（生产库 5535 只 ×
1377 行 ≈ 760 万行 list[dict]），16GB 机器上前台占用偏多时周期特征阶段
MemoryError → 周期 error → 巡检每分钟告警轰炸。

本测试锁定两点：
1. lookback_days 生效（不回全历史，加载行数随窗口收敛）；
2. **值不变**：窗口内（≥310 交易日）算出的特征与全历史口径一致
   （特征最长窗口 f_dist_high_250 = 250 日 + 前置丢弃 ~60 行）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aiq.data.point_in_time import PointInTimeView


class _FakeStore:
    """最小 store：提供 load_bars_many（记录 start 参数）+ data_version 依赖。"""

    def __init__(self, n_rows: int = 800) -> None:
        self.n_rows = n_rows
        self.calls: list[dict] = []

    def load_bars_many(self, symbols, data_version, start=None, end=None):
        self.calls.append({"start": start, "end": end})
        dates = pd.bdate_range("2023-01-02", periods=self.n_rows)
        if start:
            dates = dates[dates >= pd.Timestamp(start)]
        out = {}
        for s in symbols:
            base = 10.0 + (hash(s) % 50)
            # close 由**日期**决定（非行号），确保按 start 截取后近端值不变——
            # 与真实行情一致（某日的收盘价不因查询起点改变）
            out[s] = [
                {"symbol": s, "trade_date": d.strftime("%Y-%m-%d"),
                 "open": base, "high": base * 1.01, "low": base * 0.99,
                 "close": base + (d.day % 5) * 0.1, "volume": 1000 + d.day,
                 "amount": 1e6, "data_version": data_version}
                for d in dates
            ]
        return out


def test_lookback_days_passed_to_store():
    """lookback_days 必须转换为 start 传给 load_bars_many（不再全量拉取）。"""
    store = _FakeStore()
    view = PointInTimeView(store, pd.Timestamp("2026-09-15 15:00"), "v1")
    view.bars_bulk_map(["000001", "600000"], lookback_days=600)
    assert store.calls, "未调用 load_bars_many"
    start = store.calls[0]["start"]
    assert start is not None, "start 未透传 —— 仍会拉全历史（OOM 风险）"
    # 600 自然日前 = 2026-09-15 - 600d = 2025-01-23
    expect = (pd.Timestamp("2026-09-15") - pd.Timedelta(days=600)).strftime("%Y-%m-%d")
    assert start == expect


def test_shorter_window_keeps_recent_bars():
    """窗口内最近 K 根 bar 必须与全窗口一致（保证特征无变化）。"""
    store = _FakeStore(n_rows=1500)
    view = PointInTimeView(store, pd.Timestamp("2026-09-15 15:00"), "v1")
    wide = view.bars_bulk_map(["000001"], lookback_days=100000)
    narrow = view.bars_bulk_map(["000001"], lookback_days=600)
    assert "000001" in wide and "000001" in narrow
    a = wide["000001"]["close"].to_numpy()
    b = narrow["000001"]["close"].to_numpy()
    # 窗口更短 → 行数更少，但尾部（决定特征的近端）必须逐点一致
    assert len(b) < len(a)
    k = min(len(b), 310)
    assert np.allclose(a[-k:], b[-k:]), "近端 bar 不一致 —— 特征会漂移"
    # 且尾部每点的日期也对齐（防错位）
    assert wide["000001"]["trade_date"].iloc[-k:].tolist() == \
        narrow["000001"]["trade_date"].iloc[-k:].tolist()
