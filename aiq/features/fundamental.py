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
        # P（审查修复）：None/NaN/inf 一律跳过——inf 透传会污染
        # residual_neutral_size 回归与后续清洗（np.float32 NaN 不满足
        # isinstance(v, float)——统一用 np.isfinite 判断）
        if v is None:
            continue
        try:
            vf = float(v)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(vf):
            continue
        out[name] = vf
    if "market_cap" in out and np.isfinite(out["market_cap"]) and out["market_cap"] > 0:
        out["market_cap_log"] = float(np.log(out["market_cap"]))
    return out
