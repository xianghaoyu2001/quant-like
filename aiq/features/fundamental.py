"""基本面特征（按公告日对齐，杜绝用报告期未来值）。"""

from __future__ import annotations

import numpy as np

import pandas as pd


def features(fund_df: pd.DataFrame) -> dict:
    """fund_df 来自 view.fundamentals（announce_date <= T），取最新一条。"""
    out: dict = {}
    if fund_df is None or fund_df.empty:
        return out
    last = fund_df.iloc[-1]
    for col, name in (
        ("pe", "pe"), ("pb", "pb"), ("roe", "roe"),
        ("net_profit_yoy", "net_profit_yoy"), ("revenue_yoy", "revenue_yoy"),
        ("dividend_yield", "dividend_yield"), ("market_cap", "market_cap"),
    ):
        v = last.get(col)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        out[name] = float(v)
    if "market_cap" in out and out["market_cap"] > 0:
        out["market_cap_log"] = float(np.log(out["market_cap"]))
    return out
