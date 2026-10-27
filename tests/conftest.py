"""测试公共设施：内存 SQLite + 合成行情数据。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# 2026-10-27 提效（P3）：测试默认离线——无外网时避免 industry/provider 的
# 15s 超时拖慢全量测试（实测单测 15s × 多处）。生产不设该变量，行为不变。
os.environ.setdefault("AIQ_OFFLINE", "1")

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.data.sqlite_store import SqliteStore  # noqa: E402

DATA_VERSION = "v1"


@pytest.fixture
def store(tmp_path):
    return SqliteStore(tmp_path / "test.db")


@pytest.fixture
def synth_bars():
    """3 只股票 × 200 个交易日的合成日线。"""
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-02", periods=200)
    out = {}
    for sym in ["688981", "688001", "600519"]:
        price = 100 * np.cumprod(1 + rng.normal(0, 0.02, len(dates)))
        df = pd.DataFrame({
            "symbol": sym,
            "trade_date": [d.strftime("%Y-%m-%d") for d in dates],
            "open": price * 0.999, "high": price * 1.01, "low": price * 0.99,
            "close": price,
            "volume": rng.uniform(1e6, 5e6, len(dates)),
            "amount": None,
            "limit_up": price * 1.1, "limit_down": price * 0.9, "suspended": 0,
        })
        out[sym] = df
    return out


def seed_store(store: SqliteStore, bars: dict[str, pd.DataFrame],
               dv: str = DATA_VERSION) -> None:
    for df in bars.values():
        store.upsert_bars(df.to_dict("records"), dv)


def make_feature_frame(bars_by_symbol: dict[str, pd.DataFrame], n_dates: int = 150) -> pd.DataFrame:
    """构造带 date 列的简单特征表（供切分/标签测试）。"""
    from aiq.features.pipeline import compute_features_bulk
    return compute_features_bulk(bars_by_symbol, {}, "test")
