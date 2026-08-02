"""情绪/资金流数据层与特征附加：建表、写入、as-of 读取、防泄漏行为。"""

from __future__ import annotations

import pandas as pd

from aiq.features.pipeline import _add_sentiment, _load_sentiment_by_date


def test_sentiment_tables_exist(store):
    """三个情绪表在初始化后应存在。"""
    for t in ("fund_flow_daily", "limit_up_pool", "lhb_record"):
        rows = store.query("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (t,))
        assert rows, f"表 {t} 不存在"


def test_sentiment_write_and_read(store):
    """写入资金流/涨停/龙虎榜后能按日期读到。"""
    store.executemany(
        "INSERT OR REPLACE INTO fund_flow_daily(trade_date, symbol, main_net, "
        "super_large_net, large_net, change_pct, turnover_rate, amount) "
        "VALUES(?,?,?,?,?,?,?,?)",
        [("2026-08-01", "688981", -1e7, -5e6, -3e6, 2.5, 1.2, 5e8)])
    store.executemany(
        "INSERT OR REPLACE INTO limit_up_pool(trade_date, symbol, change_pct, "
        "latest_price, turnover_rate, first_limit_time, last_limit_time, "
        "open_times, limit_stat, flow_amt, is_zt) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        [("2026-08-01", "688981", 10.0, 50.0, 3.0, "092500", "093000", 2, "2/2", 8e7, 1)])
    store.executemany(
        "INSERT OR REPLACE INTO lhb_record(trade_date, symbol, name, change_pct, "
        "close_price, net_buy, buy_amt, sell_amt) VALUES(?,?,?,?,?,?,?,?)",
        [("2026-08-01", "688981", "测试", 10.0, 50.0, 3e8, 5e8, 2e8)])

    sent = _load_sentiment_by_date(store)
    assert sent, "情绪快照为空"
    assert "2026-08-01" in sent
    rec = sent["2026-08-01"]["688981"]
    assert rec["f_main_net"] == -1e7
    assert rec["f_is_zt"] == 1.0
    assert rec["f_zt_cont"] == 2.0
    assert rec["f_lhb_net"] == 3e8


def test_sentiment_attach_and_empty(store):
    """特征附加：有快照时附加列；空快照静默返回（历史段无列）。"""
    store.executemany(
        "INSERT OR REPLACE INTO fund_flow_daily(trade_date, symbol, main_net) "
        "VALUES(?,?,?)",
        [("2026-08-01", "688981", 1e8), ("2026-08-01", "600519", 2e8)])
    sent = _load_sentiment_by_date(store)

    df = pd.DataFrame([
        {"symbol": "688981", "date": "2026-08-01", "f_ret_5": 0.01},
        {"symbol": "600519", "date": "2026-08-01", "f_ret_5": 0.02},
        {"symbol": "000001", "date": "2026-08-01", "f_ret_5": 0.03},
    ])
    out = _add_sentiment(df, sent)
    assert "f_main_net" in out.columns
    # as-of 对齐：688981/600519 有值，000001 无快照为 NaN
    assert out.loc[0, "f_main_net"] == 1e8
    assert out.loc[1, "f_main_net"] == 2e8
    assert pd.isna(out.loc[2, "f_main_net"])

    # 空快照：不产生情绪列
    out2 = _add_sentiment(df, {})
    assert not any(c.startswith("f_main_net") for c in out2.columns)


def test_sentiment_asof_no_lookahead(store):
    """防泄漏：历史日期无快照时情绪列为 NaN（不会用到未来快照）。"""
    store.executemany(
        "INSERT OR REPLACE INTO fund_flow_daily(trade_date, symbol, main_net) "
        "VALUES(?,?,?)",
        [("2026-08-01", "688981", 1e8)])
    sent = _load_sentiment_by_date(store)
    df = pd.DataFrame([
        {"symbol": "688981", "date": "2026-07-30", "f_ret_5": 0.01},  # 无快照的历史日期
        {"symbol": "688981", "date": "2026-08-01", "f_ret_5": 0.02},  # 有快照
    ])
    out = _add_sentiment(df, sent)
    assert pd.isna(out.loc[0, "f_main_net"]), "历史日期不应获得未来快照值"
    assert out.loc[1, "f_main_net"] == 1e8
