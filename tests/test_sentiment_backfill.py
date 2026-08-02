"""情绪历史回填测试（P1-10）。"""

from __future__ import annotations

import pandas as pd

from aiq.data import incremental, sentiment_sources


def _zt_df() -> pd.DataFrame:
    return pd.DataFrame([{"symbol": "600519", "change_pct": 10.0, "latest_price": 100.0,
                          "turnover_rate": 1.0, "first_limit_time": "093000",
                          "last_limit_time": "150000", "open_times": 0,
                          "limit_stat": "1/1", "flow_amt": 1e8, "is_zt": 1}])


def _lhb_df() -> pd.DataFrame:
    return pd.DataFrame([{"trade_date": "2024-01-02", "symbol": "600519",
                          "name": "贵州茅台", "change_pct": 10.0, "close_price": 100.0,
                          "net_buy": 1e8, "buy_amt": 2e8, "sell_amt": 1e8}])


def test_update_sentiment_data_historical_date(store, monkeypatch):
    """历史日期回填：涨停池/龙虎榜落库，资金流跳过（仅即时可抓）。"""
    monkeypatch.setattr(sentiment_sources, "fetch_limit_up_pool",
                        lambda date=None: _zt_df())
    monkeypatch.setattr(sentiment_sources, "fetch_lhb",
                        lambda s, e: _lhb_df())
    ff_called: list = []
    monkeypatch.setattr(sentiment_sources, "fetch_fund_flow",
                        lambda: (ff_called.append(1), pd.DataFrame())[1])
    n = incremental.update_sentiment_data(store, date="2024-01-02")
    assert n > 0
    assert ff_called == []                        # 历史回填不抓即时资金流
    zt = store.query("SELECT trade_date, symbol FROM limit_up_pool")
    assert zt[0]["trade_date"] == "2024-01-02"
    lhb = store.query("SELECT trade_date, symbol FROM lhb_record")
    assert lhb[0]["trade_date"] == "2024-01-02"


def test_backfill_sentiment_script_importable():
    import scripts.backfill_sentiment  # noqa: F401
