"""行业中性化特征测试（P1-7）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aiq.data.industry import load_industry_map
from aiq.features.pipeline import _add_industry_cs


def _df() -> pd.DataFrame:
    """2 日 × 4 股：两个行业各 2 只，f_pe 行业内一高一低。"""
    rows = [
        {"date": "2024-01-02", "symbol": "600001", "f_pe": 10.0, "f_ret_5": 0.01},
        {"date": "2024-01-02", "symbol": "600002", "f_pe": 20.0, "f_ret_5": 0.03},
        {"date": "2024-01-02", "symbol": "000001", "f_pe": 15.0, "f_ret_5": 0.02},
        {"date": "2024-01-02", "symbol": "000002", "f_pe": 30.0, "f_ret_5": 0.05},
        {"date": "2024-01-03", "symbol": "600001", "f_pe": 11.0, "f_ret_5": 0.01},
        {"date": "2024-01-03", "symbol": "600002", "f_pe": 21.0, "f_ret_5": 0.03},
        {"date": "2024-01-03", "symbol": "000001", "f_pe": 16.0, "f_ret_5": 0.02},
        {"date": "2024-01-03", "symbol": "000002", "f_pe": 31.0, "f_ret_5": 0.05},
    ]
    return pd.DataFrame(rows)


def test_industry_cs_columns_generated():
    ind = {"600001": "白酒", "600002": "白酒", "000001": "银行", "000002": "银行"}
    out = _add_industry_cs(_df(), ind)
    assert "f_cs_ind_pe" in out.columns
    assert "f_industry_code" in out.columns
    # P1 内存优化：行业中性化仅对核心 6 列（pe/pb/roe/净利yoy/ret20/ret60）生成
    assert "f_cs_ind_ret_5" not in out.columns
    # 行业内排名（rank(pct=True)：组内 2 值时低者 0.5、高者 1.0）
    row = out[(out["date"] == "2024-01-02") & (out["symbol"] == "600001")]
    assert float(row["f_cs_ind_pe"].iloc[0]) == 0.5
    row2 = out[(out["date"] == "2024-01-02") & (out["symbol"] == "600002")]
    assert float(row2["f_cs_ind_pe"].iloc[0]) == 1.0


def test_industry_cs_no_map_returns_unchanged():
    out = _add_industry_cs(_df(), None)
    assert "f_cs_ind_pe" not in out.columns
    assert "f_industry_code" not in out.columns


def test_load_industry_map_from_store(store):
    """industry 落库后 load_industry_map 直接读库（不触发网络抓取）。"""
    store.execute(
        "INSERT INTO instrument(symbol, name, board, status) VALUES('600519', '贵州茅台', '主板', 'active')")
    store.execute("UPDATE instrument SET industry='白酒' WHERE symbol='600519'")
    m = load_industry_map(store)
    assert m == {"600519": "白酒"}
