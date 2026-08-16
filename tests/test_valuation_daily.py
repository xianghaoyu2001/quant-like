"""M3 回归（2026-08-16）：估值数据每日增量与新鲜度自检。

- update_valuation_snapshot：盘后快照只写口径一致的列（pb_mrq/换手/流通市值），
  pe_ttm/ps_ttm 不写（快照 f9 是动态市盈率，混写漂移特征分布）；
  同日重跑 COALESCE 不擦除。
- check_valuation_freshness：pe_ttm 超期未回补 → 告警（防估值特征静默失效）。
"""

from __future__ import annotations

import pandas as pd

from aiq.data.incremental import (check_valuation_freshness,
                                  update_valuation_snapshot)

DATA_VERSION = "v1"

_SNAP = pd.DataFrame([
    {"symbol": "600519", "pb": 8.5, "turnover_rate": 0.62, "float_cap": 2.1e11,
     "pe": 25.0},
    {"symbol": "688981", "pb": 4.2, "turnover_rate": 1.8, "float_cap": 5.4e10,
     "pe": 60.0},
])


def test_snapshot_writes_consistent_columns_only(store):
    n = update_valuation_snapshot(store, DATA_VERSION, date="2026-08-14",
                                  snapshot=_SNAP)
    assert n == 2
    rows = store.query(
        "SELECT * FROM daily_valuation WHERE trade_date='2026-08-14'")
    by_sym = {r["symbol"]: r for r in rows}
    assert by_sym["600519"]["pb_mrq"] == 8.5
    assert by_sym["600519"]["turnover_rate"] == 0.62
    assert by_sym["600519"]["market_cap"] == 2.1e11      # 流通市值（f21 口径）
    # 动态市盈率不写入 pe_ttm（口径不一致，防特征分布漂移）
    assert by_sym["600519"]["pe_ttm"] is None
    assert by_sym["688981"]["ps_ttm"] is None


def test_snapshot_rerun_same_day_keeps_values(store):
    update_valuation_snapshot(store, DATA_VERSION, date="2026-08-14",
                              snapshot=_SNAP)
    # 第二次（如快照重抓）不清空已有值
    update_valuation_snapshot(store, DATA_VERSION, date="2026-08-14",
                              snapshot=_SNAP)
    rows = store.query(
        "SELECT * FROM daily_valuation WHERE trade_date='2026-08-14'")
    assert all(r["pb_mrq"] is not None for r in rows)


def test_snapshot_merge_preserves_baidu_pe(store):
    """快照行不得擦除百度回补的 pe_ttm（COALESCE 互补）。"""
    store.upsert_valuation([
        {"symbol": "600519", "trade_date": "2026-08-14", "pe_ttm": 24.1,
         "pb_mrq": None, "ps_ttm": 5.5, "turnover_rate": None,
         "market_cap": None}], DATA_VERSION)
    update_valuation_snapshot(store, DATA_VERSION, date="2026-08-14",
                              snapshot=_SNAP)
    r = store.query_one(
        "SELECT * FROM daily_valuation WHERE symbol='600519' "
        "AND trade_date='2026-08-14'")
    assert r["pe_ttm"] == 24.1
    assert r["ps_ttm"] == 5.5
    assert r["pb_mrq"] == 8.5


def test_freshness_detection(store):
    fresh, _ = check_valuation_freshness(store, DATA_VERSION, today="2026-08-16")
    assert not fresh   # 无数据 → 过期

    # 5 天前回补 → 新鲜
    store.upsert_valuation([
        {"symbol": "600519", "trade_date": "2026-08-11", "pe_ttm": 24.1,
         "pb_mrq": None, "ps_ttm": None, "turnover_rate": None,
         "market_cap": None}], DATA_VERSION)
    fresh, msg = check_valuation_freshness(store, DATA_VERSION, today="2026-08-16")
    assert fresh

    # 只剩 40 天前的旧数据 → 过期并提示回补命令
    store.execute("DELETE FROM daily_valuation WHERE trade_date='2026-08-11'")
    store.upsert_valuation([
        {"symbol": "600519", "trade_date": "2026-07-07", "pe_ttm": 23.0,
         "pb_mrq": None, "ps_ttm": None, "turnover_rate": None,
         "market_cap": None}], DATA_VERSION)
    fresh, msg = check_valuation_freshness(store, DATA_VERSION, today="2026-08-16")
    assert not fresh and "fetch_valuation" in msg
