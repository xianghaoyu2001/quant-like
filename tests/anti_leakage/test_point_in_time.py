"""as-of 视图：任何查询不得返回 up_to 之后的数据。"""

from __future__ import annotations

import pandas as pd

from aiq.data.point_in_time import PointInTimeView
from tests.conftest import seed_store


def test_bars_exclude_future(store, synth_bars):
    seed_store(store, synth_bars)
    dv = "v1"

    # 收盘后查询：trade_date <= 当日
    view = PointInTimeView(store, pd.Timestamp("2024-06-15 15:30"), dv)
    bars = view.bars("688981")
    assert bars["trade_date"].max() <= pd.Timestamp("2024-06-15")

    # 盘中查询：不含当日（当日 bar 未完成）
    intraday = PointInTimeView(store, pd.Timestamp("2024-06-15 10:00"), dv)
    b2 = intraday.bars("688981")
    assert b2["trade_date"].max() < pd.Timestamp("2024-06-15")

    # 很早的 as-of：应返回空或很少
    early = PointInTimeView(store, pd.Timestamp("2024-01-03 10:00"), dv)
    b3 = early.bars("688981")
    assert len(b3) <= 2


def test_news_asof_filtered(store):
    store.execute(
        "INSERT INTO news(symbol, title, content, publish_time, source, url) VALUES(?,?,?,?,?,?)",
        ("688981", "旧闻", "x", "2024-06-10 09:00:00", "s", "u1"))
    store.execute(
        "INSERT INTO news(symbol, title, content, publish_time, source, url) VALUES(?,?,?,?,?,?)",
        ("688981", "未来新闻", "y", "2024-06-20 09:00:00", "s", "u2"))

    view = PointInTimeView(store, pd.Timestamp("2024-06-15 10:00"), "v1")
    news = view.news(["688981"])
    assert len(news) == 1
    assert news.iloc[0]["title"] == "旧闻"


def test_news_asof_same_day_no_leak(store):
    """同日 14:00 的新闻在 10:00 的 as-of 视图必须不可见（空格/T 分隔均需正确）。"""
    for fmt, url in (("2024-06-20 14:00:00", "u-space"), ("2024-06-20T14:00:00", "u-t")):
        store.execute(
            "INSERT INTO news(symbol, title, content, publish_time, source, url) VALUES(?,?,?,?,?,?)",
            ("688981", f"同日午后-{url}", "x", fmt, "s", url))

    view = PointInTimeView(store, pd.Timestamp("2024-06-20 10:00"), "v1")
    news = view.news(["688981"])
    assert news.empty, "10:00 的 as-of 视图不得包含同日 14:00 的新闻"

    view2 = PointInTimeView(store, pd.Timestamp("2024-06-20 14:30"), "v1")
    news2 = view2.news(["688981"])
    assert len(news2) == 2


def test_fundamental_asof(store):
    # 未来公告的基本面在 T 时刻不可见（PK 含 report_date，重复报告期用不同报告期）
    store.execute(
        "INSERT INTO fundamental(symbol, announce_date, report_date, roe, data_version) "
        "VALUES(?,?,?,?,?)", ("688981", "2024-06-20", "2024-06-30", 15.0, "v1"))
    store.execute(
        "INSERT INTO fundamental(symbol, announce_date, report_date, roe, data_version) "
        "VALUES(?,?,?,?,?)", ("688981", "2024-06-01", "2024-03-31", 12.0, "v1"))

    view = PointInTimeView(store, pd.Timestamp("2024-06-15 10:00"), "v1")
    fund = view.fundamentals("688981")
    assert len(fund) == 1
    assert float(fund.iloc[0]["roe"]) == 12.0
