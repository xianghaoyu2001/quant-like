"""P1-10 回归锁：东财（akshare 版）三个归一化函数必须存在且列名/单位正确。

背景（2026-10-25 审查，已复核·证实）：这三个函数在"死代码清理"中被删除，
但 spot_snapshot / daily_hist / news 的降级分支仍在调用 → 东财解封即
NameError，异常被 _em_trip() 吞掉并自锁 5 分钟，表现为"解封后依然无数据"。
"""

from __future__ import annotations

import pandas as pd

from aiq.data.provider import _norm_em_bars, _norm_em_news, _norm_em_spot


def test_norm_em_spot_standard_columns():
    raw = pd.DataFrame([{
        "代码": "688001", "名称": "华兴源创", "最新价": 30.5, "昨收": 30.0,
        "今开": 30.1, "最高": 30.9, "最低": 29.8, "成交量": 12345,
        "成交额": 3.8e8, "涨跌幅": 1.67, "换手率": 2.0,
        "市盈率-动态": 55.0, "市净率": 4.1, "总市值": 1.2e10, "流通市值": 9e9,
    }])
    out = _norm_em_spot(raw)
    assert out.loc[0, "symbol"] == "688001"
    assert out.loc[0, "name"] == "华兴源创"
    for c in ("price", "prev_close", "open", "high", "low", "volume", "amount",
              "change_pct", "turnover_rate", "pe", "pb", "market_cap", "float_cap"):
        assert c in out.columns, f"缺标准列 {c}"
    assert abs(out.loc[0, "price"] - 30.5) < 1e-9


def test_norm_em_bars_volume_unit_and_symbol():
    """成交量必须由"手"换成"股"（×100），否则量类特征差 100 倍。"""
    raw = pd.DataFrame([{
        "日期": "2026-10-23", "开盘": 10.0, "收盘": 10.5, "最高": 10.6,
        "最低": 9.9, "成交量": 1000, "成交额": 1.0e6,
        "涨跌幅": 5.0, "换手率": 1.1,
    }])
    out = _norm_em_bars("600519", raw)
    assert out.loc[0, "symbol"] == "600519"
    assert out.loc[0, "trade_date"] == "2026-10-23"
    assert out.loc[0, "close"] == 10.5
    assert out.loc[0, "volume"] == 1000 * 100.0


def test_norm_em_news_standard_columns():
    raw = pd.DataFrame([{
        "新闻标题": "某公司被立案调查", "新闻内容": "...", "发布时间": "2026-10-23 09:00:00",
        "文章来源": "证券时报", "新闻链接": "https://x/y",
    }])
    out = _norm_em_news("688001", raw)
    assert list(out.columns) == ["symbol", "title", "content", "publish_time",
                                 "source", "url"]
    assert out.loc[0, "symbol"] == "688001"
    assert out.loc[0, "publish_time"] == "2026-10-23T09:00:00"
    assert out.loc[0, "title"] == "某公司被立案调查"


def test_norm_em_news_missing_title_returns_empty():
    assert _norm_em_news("688001", pd.DataFrame([{"foo": 1}])).empty
