"""基本面 as-of 取值测试（2026-09-10 roe 遮蔽根因回归）。

fundamental 表混存财务摘要行（roe/revenue_yoy 有值）与每日估值行（pe/pb 有值，
roe/revenue_yoy=None）。取"最新公告行的各字段"会让估值行遮住财报的 roe——
实盘推理 roe 恒缺失（训练窗口无估值行故有值）→ 训练-推理分布不一致。
本测试锁定：逐字段回溯最近非空值，且不引入未来函数。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aiq.features import fundamental as F
from aiq.features.pipeline import _fund_asof_fast, _fund_lookup


def _fund_df() -> pd.DataFrame:
    """财报行（8/30 有 roe）→ 之后每日估值行（roe=None，pe 递增）。"""
    rows = [
        {"symbol": "000001", "announce_date": "2026-08-30", "report_date": "2026-06-30",
         "pe": np.nan, "pb": np.nan, "roe": 5.22, "revenue_yoy": 1.78,
         "net_profit_yoy": 3.1, "dividend_yield": np.nan, "market_cap": np.nan},
    ]
    for i, d in enumerate(("2026-08-31", "2026-09-01", "2026-09-09")):
        rows.append({"symbol": "000001", "announce_date": d, "report_date": d,
                     "pe": 4.4 + i * 0.1, "pb": 0.49, "roe": np.nan,
                     "revenue_yoy": np.nan, "net_profit_yoy": np.nan,
                     "dividend_yield": np.nan, "market_cap": 1e11})
    return pd.DataFrame(rows)


def test_roe_not_masked_by_valuation_row():
    """估值行不得遮蔽财报的 roe/revenue_yoy（原 iloc[-1] 的 bug）。"""
    out = F.features(_fund_df())
    assert out["roe"] == 5.22, "roe 被估值行遮蔽"
    assert out["revenue_yoy"] == 1.78
    assert out["net_profit_yoy"] == 3.1
    # 估值字段仍取最新一行
    assert out["pe"] == pytest.approx(4.6)
    # P0（2026-10-24）：fundamental **不再**产出 market_cap / market_cap_log——
    # 它与 `_add_valuation` 的 `f_market_cap_log` 列名撞车且数据源更差
    # （fundamental.market_cap 仅 23% 覆盖、只有 2026 有值），会把估值版本
    # （daily_valuation.market_cap，84.9%）覆盖成 96% NaN。此处锁住"不产出"。
    assert "market_cap" not in out
    assert "market_cap_log" not in out


def test_bulk_asof_matches_live_semantics_and_no_lookahead():
    """批量前向填充路径与实盘一致；公告日之后才可见（无未来函数）。"""
    lk = _fund_lookup(_fund_df())
    latest = _fund_asof_fast(lk, "2026-09-09")
    assert latest["roe"] == pytest.approx(5.22)
    assert latest["pe"] == pytest.approx(4.6)
    # 财报公告日之前：roe 不可见
    before = _fund_asof_fast(lk, "2026-08-15")
    assert "roe" not in before
    # 财报公告当日即可见，且此时尚无估值行 → 无 pe
    on = _fund_asof_fast(lk, "2026-08-30")
    assert on["roe"] == pytest.approx(5.22) and "pe" not in on


def test_features_empty_and_all_nan():
    assert F.features(pd.DataFrame()) == {}
    df = pd.DataFrame([{"announce_date": "2026-09-01", "pe": np.nan, "pb": np.nan,
                        "roe": np.nan, "revenue_yoy": np.nan, "net_profit_yoy": np.nan,
                        "dividend_yield": np.nan, "market_cap": np.nan}])
    assert F.features(df) == {}
