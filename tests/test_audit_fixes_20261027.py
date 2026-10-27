# -*- coding: utf-8 -*-
"""A1–A5/A7 修复的回归锁（2026-10-27 t1 数据审计 → 修复）。

每条对应审计报告 `E:\西西弗斯\audit\t1-data-feature.md` 的一个条目：

  A1 f_turnover 量纲 100 倍：baostock 的 turn 是百分数、DB 口径是小数 →
     `to_db_turnover_units` 换算 + `upsert_valuation` 单位守卫；
  A2 关键输入覆盖率门 + f_turnover/f_market_cap_log 的日频 as-of 回退；
  A3 轮转窗口按每股票 qfq/raw 状态决定（不再固定 12 天，上限 400 天）；
  A4 腾讯日线 volume 是手 → ×100 换成股（与东财/新浪/baostock 对齐）；
  A5 轮转批次跨板块交错（旧实现连续区块 → 整块板块同时缺 amount）；
  A7 指数/个股代码撞车（000905/000852）→ `is_index_symbol` 校验 + 回退 000300。
"""
from __future__ import annotations

import datetime as _dt
import logging

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# A1：换手率量纲
# ---------------------------------------------------------------------------
def test_to_db_turnover_units_baostock_percent_to_decimal():
    from aiq.data.valuation import to_db_turnover_units

    df = pd.DataFrame({"symbol": ["600519", "688981"],
                       "trade_date": ["2026-09-01", "2026-09-01"],
                       "turnover_rate": [0.79, 1.5], "pe_ttm": [20.0, 30.0]})
    out = to_db_turnover_units(df, "baostock")
    assert out["turnover_rate"].tolist() == pytest.approx([0.0079, 0.015])
    # 其它列不动
    assert out["pe_ttm"].tolist() == [20.0, 30.0]
    # 非百分数源原样返回（akshare 新浪 turnover 本身就是小数）
    same = to_db_turnover_units(df, "sina")
    assert same["turnover_rate"].tolist() == [0.79, 1.5]


def test_to_db_turnover_units_empty_and_missing_column_safe():
    from aiq.data.valuation import to_db_turnover_units

    assert to_db_turnover_units(None, "baostock") is None
    empty = pd.DataFrame({"symbol": [], "turnover_rate": []})
    assert to_db_turnover_units(empty, "baostock").empty
    no_tr = pd.DataFrame({"symbol": ["600519"], "pe_ttm": [20.0]})
    out = to_db_turnover_units(no_tr, "baostock")
    assert "turnover_rate" not in out.columns


def test_upsert_valuation_unit_guard_percent_batch(store, caplog):
    """整批百分数（baostock 回填事故形态）→ 写库前被 /100 + WARNING。"""
    rows = [{"symbol": f"60000{i}", "trade_date": "2026-09-01",
             "pe_ttm": 10.0, "pb_mrq": 1.0, "ps_ttm": None,
             "turnover_rate": v, "market_cap": 1e10}
            for i, v in enumerate((2.9, 2.8, 3.05, 1.2))]
    with caplog.at_level(logging.WARNING):
        store.upsert_valuation(rows, "v1")
    got = [r["turnover_rate"] for r in store.query(
        "SELECT turnover_rate FROM daily_valuation WHERE trade_date='2026-09-01' "
        "ORDER BY symbol")]
    assert got == pytest.approx([0.029, 0.028, 0.0305, 0.012])
    assert any("单位守卫" in r.getMessage() for r in caplog.records)


def test_upsert_valuation_unit_guard_decimal_batch_untouched(store, caplog):
    rows = [{"symbol": f"60000{i}", "trade_date": "2026-09-01",
             "pe_ttm": None, "pb_mrq": None, "ps_ttm": None,
             "turnover_rate": v, "market_cap": None}
            for i, v in enumerate((0.029, 0.031, 0.02))]
    with caplog.at_level(logging.WARNING):
        store.upsert_valuation(rows, "v1")
    got = [r["turnover_rate"] for r in store.query(
        "SELECT turnover_rate FROM daily_valuation WHERE trade_date='2026-09-01'")]
    assert got == pytest.approx([0.029, 0.031, 0.02])
    assert not any("单位守卫" in r.getMessage() for r in caplog.records)


def test_upsert_valuation_unit_guard_small_batch_not_guessed(store):
    """<3 个有效值时不猜（单只高换手股 60% 是合法值）。"""
    rows = [{"symbol": "600519", "trade_date": "2026-09-01", "pe_ttm": None,
             "pb_mrq": None, "ps_ttm": None, "turnover_rate": 0.62,
             "market_cap": None}]
    store.upsert_valuation(rows, "v1")
    r = store.query_one("SELECT turnover_rate FROM daily_valuation "
                        "WHERE symbol='600519'")
    assert r["turnover_rate"] == 0.62


def test_fetch_valuation_script_baostock_branch_normalizes_turnover():
    """源码级锁：--source baostock 分支必须走 to_db_turnover_units（防复发）。"""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    src = (root / "scripts" / "fetch_valuation.py").read_text(encoding="utf-8")
    assert "to_db_turnover_units" in src, "baostock 分支未接入量纲换算"
    idx = src.index('if args.source == "baostock":')
    seg = src[idx: idx + 700]
    assert "to_db_turnover_units" in seg, "量纲换算不在 baostock 分支内"


# ---------------------------------------------------------------------------
# A2：日频估值 as-of 回退 + 关键列覆盖率门
# ---------------------------------------------------------------------------
def _val_frame(sym: str, dates, turnover=1.5, mcap=1e10):
    return pd.DataFrame({
        "symbol": [sym] * len(dates),
        "trade_date": list(dates),
        "pe_ttm": [20.0] * len(dates), "pb_mrq": [2.0] * len(dates),
        "ps_ttm": [None] * len(dates),
        "turnover_rate": [turnover] * len(dates),
        "market_cap": [mcap] * len(dates),
    })


def test_add_valuation_turnover_asof_fallback_within_tolerance():
    """A2：当日估值缺失 → f_turnover/f_market_cap_log 回退到 <=当日 的最近值。"""
    from aiq.features.pipeline import _add_valuation

    dates = pd.bdate_range("2024-01-02", periods=10).strftime("%Y-%m-%d")
    df = pd.DataFrame({"symbol": ["600000"] * len(dates), "date": list(dates)})
    v = _val_frame("600000", dates[:-1], turnover=2.5, mcap=2e10)
    out = _add_valuation(df.copy(), {"600000": v})

    assert out["f_turnover"].notna().all(), "最后一日（无当日估值）应 as-of 回退"
    assert out["f_market_cap_log"].notna().all()
    assert out.iloc[-1]["f_turnover"] == pytest.approx(2.5)
    # 列集契约不变：不新增列
    assert set(out.columns) == set(df.columns) | {
        "f_pe_ttm", "f_pb_mrq", "f_turnover", "f_market_cap_log"}


def test_add_valuation_turnover_asof_respects_tolerance():
    """A2：回退上限 7 自然日 ≈ 5 个交易日——超过则保持 NaN（不拿陈年估值）。"""
    from aiq.features.pipeline import _add_valuation

    dates = pd.bdate_range("2024-01-02", periods=10).strftime("%Y-%m-%d")
    df = pd.DataFrame({"symbol": ["600000"] * len(dates), "date": list(dates)})
    v = _val_frame("600000", dates[:3])          # 只到 01-04，最后一日 01-15
    out = _add_valuation(df.copy(), {"600000": v})
    assert out["f_turnover"].iloc[:3].notna().all()
    assert pd.isna(out["f_turnover"].iloc[-1]), "超过 7 自然日不得回退"


def test_critical_coverage_helper():
    from aiq.features.pipeline import CRITICAL_COVERAGE_COLS
    from aiq.pipeline.stages.features import _critical_coverage

    n = 100
    df = pd.DataFrame({
        "f_turnover": [1.0] * 60 + [np.nan] * 40,          # 60%
        "f_market_cap_log": [1.0] * 10 + [np.nan] * 90,    # 10%
        "f_amt_z60": [np.nan] * n,                          # 0%
        "f_amt_z20": [np.nan] * n,                          # 0%
    })
    rep = _critical_coverage(df, {"ml": {"min_critical_coverage": 0.5}})
    assert rep["threshold"] == pytest.approx(0.5)
    assert set(rep["bad"]) == {"f_market_cap_log", "f_amt_z60", "f_amt_z20"}
    assert "f_turnover" not in rep["bad"]
    # 缺列 / 空帧按 0 覆盖处理（不抛异常）
    empty = _critical_coverage(None, {})
    assert empty["n_rows"] == 0
    assert set(empty["bad"]) == set(CRITICAL_COVERAGE_COLS)
    assert empty["coverage"]["f_turnover"] == 0.0


def test_critical_coverage_threshold_from_config():
    from aiq.pipeline.stages.features import _critical_coverage

    n = 100
    df = pd.DataFrame({c: [1.0] * 80 + [np.nan] * 20
                       for c in ("f_turnover", "f_market_cap_log",
                                 "f_amt_z60", "f_amt_z20")})
    assert not _critical_coverage(df, {"ml": {"min_critical_coverage": 0.5}})["bad"]
    rep = _critical_coverage(df, {"ml": {"min_critical_coverage": 0.9}})
    assert len(rep["bad"]) == 4


# ---------------------------------------------------------------------------
# A3：逐股票轮转窗口
# ---------------------------------------------------------------------------
def test_rotation_window_covers_raw_gap():
    from aiq.data.incremental import _rotation_window
    start, days = _rotation_window("2026-10-27", "2026-08-07", "2026-08-10")
    assert start == "2026-08-07", "应回补到最早未复权行，而不是固定 12 天"
    assert days >= 60


def test_rotation_window_keeps_recent_minimum_window():
    from aiq.data.incremental import _rotation_window
    # 已收敛：昨日仍是 qfq、今日新增一行 raw → 至少保留 lookback_days 新鲜窗口
    start, days = _rotation_window("2026-10-27", "2026-10-26", "2026-10-27",
                                   lookback_days=12)
    assert days == 12
    assert start == "2026-10-15"


def test_rotation_window_no_raw_uses_config_default():
    from aiq.data.incremental import _rotation_window
    start, days = _rotation_window("2026-10-27", "2026-10-26", None,
                                   lookback_days=12, qfq_backfill_days=90)
    assert days == 90, "无未复权行时用 data.qfq_backfill_days 兜底"


def test_rotation_window_capped_at_400_days():
    from aiq.data.incremental import _rotation_window
    start, days = _rotation_window("2026-10-27", "2024-01-01", "2024-01-02")
    assert days == 400, "窗口必须被 400 天封顶（配额/耗时保护）"
    assert start == "2025-09-22"


def test_rotation_anchors_query(store):
    """A3：锚点查询返回 (最后前复权日, 最早未复权日)。"""
    from aiq.data.incremental import _rotation_anchors
    rows = [
        {"symbol": "600000", "trade_date": "2026-08-07", "open": 1, "high": 1,
         "low": 1, "close": 1, "volume": 100, "amount": None},
        {"symbol": "600000", "trade_date": "2026-08-10", "open": 1, "high": 1,
         "low": 1, "close": 1, "volume": 100, "amount": None},
    ]
    store.upsert_bars(rows[:1], "v1", source="eastmoney")
    store.upsert_bars(rows[1:], "v1", source="sina_raw")
    anchors = _rotation_anchors(store, "v1", ["600000"], "2026-01-01")
    last_qfq, first_raw = anchors["600000"]
    assert last_qfq == "2026-08-07"
    assert first_raw == "2026-08-10"


# ---------------------------------------------------------------------------
# A5：轮转批次跨板块交错
# ---------------------------------------------------------------------------
def test_rotation_batches_span_boards():
    from aiq.data.incremental import _rotation_batches
    syms = ([f"000{i:03d}" for i in range(20)]
            + [f"300{i:03d}" for i in range(20)]
            + [f"688{i:03d}" for i in range(20)])
    batches = _rotation_batches(syms, 5)
    assert len(batches) == 5
    flat = [s for b in batches for s in b]
    assert sorted(flat) == sorted(syms)              # 无重复、无遗漏
    for b in batches:
        prefixes = {s[:3] for s in b}
        assert prefixes == {"000", "300", "688"}, (
            f"批次未跨板块交错（旧实现连续区块）：{sorted(prefixes)}")
        assert len(b) == 12


# ---------------------------------------------------------------------------
# A4：腾讯日线 volume 手 → 股
# ---------------------------------------------------------------------------
def test_tencent_daily_volume_hands_to_shares(monkeypatch):
    from aiq.data import provider

    class _Resp:
        status_code = 200

        def json(self):
            return {"data": {"sh600519": {"qfqday": [
                ["2026-10-09", "1.0", "2.0", "3.0", "0.5", "12345"],
            ]}}}

    def _fake_get(*a, **kw):
        return _Resp()

    monkeypatch.setattr(provider.requests, "get", _fake_get)
    df = provider.TencentProvider().daily("600519", "2026-10-10", "2026-10-10")
    assert len(df) == 1
    assert df.iloc[0]["volume"] == pytest.approx(12345 * 100.0), (
        "腾讯 volume 单位是手，必须 ×100 换成股（A4）")

# ---------------------------------------------------------------------------
# A7：指数/个股代码撞车（唯一实现：aiq/data/index_guard.py；point_in_time 薄壳）
# ---------------------------------------------------------------------------
def _seed_symbol(store, sym: str, amount_positive: bool, n: int = 10):
    rows = []
    dates = pd.bdate_range("2026-09-01", periods=n).strftime("%Y-%m-%d")
    for d in dates:
        rows.append({"symbol": sym, "trade_date": d, "open": 1.0, "high": 1.0,
                     "low": 1.0, "close": 1.0, "volume": 1e6,
                     "amount": (1e7 if amount_positive else None)})
    store.upsert_bars(rows, "v1", source="sina_raw")


def test_is_index_symbol_distinguishes_stock_vs_index(store):
    from aiq.data.point_in_time import is_index_symbol

    _seed_symbol(store, "000300", amount_positive=False)   # 指数伪行：amount 空
    _seed_symbol(store, "000905", amount_positive=True)    # 个股：有成交额
    store.execute("INSERT INTO instrument(symbol,name,board,is_st,status) "
                  "VALUES('000905','厦门港务','000',0,'active')")
    assert is_index_symbol(store, "000300", "v1") is True
    assert is_index_symbol(store, "000905", "v1") is False, "000905 在库内是个股"
    # 无数据且不在 instrument 的代码按"不可交易/指数语义"处理（不误判成个股）；
    # 真正能否当基准由 resolve_benchmark 的"0 行行情"分支拒绝。
    assert is_index_symbol(store, "399300", "v1") is True


def test_resolve_benchmark_falls_back_from_stock_code(store):
    from aiq.data.index_guard import resolve_benchmark

    _seed_symbol(store, "000300", amount_positive=False)
    _seed_symbol(store, "000905", amount_positive=True)
    store.execute("INSERT INTO instrument(symbol,name,board,is_st,status) "
                  "VALUES('000905','厦门港务','000',0,'active')")
    got, reason = resolve_benchmark(store, "000905")
    assert got == "000300" and reason, "个股代码必须回退 000300 并给出原因"
    assert resolve_benchmark(store, "000300") == ("000300", "")
    # 无行情代码同样回退（0 行无法计算基准收益）
    got2, reason2 = resolve_benchmark(store, "399300")
    assert got2 == "000300" and reason2


def test_market_index_falls_back_from_stock_code(store):
    from datetime import datetime
    from aiq.data.point_in_time import PointInTimeView

    _seed_symbol(store, "000300", amount_positive=False)
    # 000905 个股：价格 8.13（若被当指数，f_rel_ret/regime 就吃个股曲线）
    rows = []
    for d in pd.bdate_range("2026-09-01", periods=10).strftime("%Y-%m-%d"):
        rows.append({"symbol": "000905", "trade_date": d, "open": 8.0,
                     "high": 8.2, "low": 7.9, "close": 8.13,
                     "volume": 1e6, "amount": 1e7})
    store.upsert_bars(rows, "v1", source="sina_raw")
    store.execute("INSERT INTO instrument(symbol,name,board,is_st,status) "
                  "VALUES('000905','厦门港务','000',0,'active')")

    view = PointInTimeView(store, datetime(2026, 9, 30, 15, 0), "v1")
    fallback = view.market_index("000905")
    idx = view.market_index("000300")
    assert not fallback.empty and not idx.empty
    # 回退后拿到的是 000300 序列（close=1.0），不是 8.13 的个股
    assert fallback["close"].tolist() == idx["close"].tolist()
    assert fallback["close"].iloc[0] == pytest.approx(1.0)
# ---------------------------------------------------------------------------
