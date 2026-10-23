"""日线「调整版优先」闸门 + 前复权轮转（A 审计 P0-2，2026-10-23）。

背景：2026-08-07 东财封锁后日更主力源变成新浪直连 `sina_raw`（**不复权**），
把自己写死 —— `upsert_bars` 原闸门 `WHERE daily_bar.source = excluded.source`
让任何跨源写入都失败，包括"用前复权覆盖不复权"。结果 ≤08-06 是前复权、
≥09-30 是不复权，两条价格基在同一个 close 序列里，实测 15% 的 (symbol,date)
两版比值 ≠1、最大 1.023（1~2.3% 水平漂移，`|日收益|>21%` 指标看不到）。

这里锁定四件事：
1. 前复权（ADJUSTED_SOURCES）**可以**覆盖不复权（RAW_SOURCES）—— 本次修复的核心；
2. 不复权**不能**覆盖前复权；
3. 同为不复权/不同源之间**不互相覆盖**（原语义保留）；不同源的调整版之间也不覆盖
   （各自复权基准日不同，互盖会制造新的假跳变）；
4. `limit_up/limit_down` 的 NULL 不覆盖已知（COALESCE 语义不变）。
外加轮转行为：只碰 1/parts、游标可续、只写前复权源。
"""

from __future__ import annotations

import pandas as pd
import pytest

from aiq.data import incremental
from aiq.data.sqlite_store import ADJUSTED_SOURCES, RAW_SOURCES, SqliteStore

DV = "v1"


def _bar(sym="600519", d="2026-10-22", close=100.0, limit_up=None):
    return {"symbol": sym, "trade_date": d, "open": close, "high": close * 1.01,
            "low": close * 0.99, "close": close, "volume": 1e6, "amount": None,
            "limit_up": limit_up, "limit_down": None, "suspended": 0}


def _one(store, sym="600519", d="2026-10-22"):
    return store.query_one("SELECT close, source, limit_up FROM daily_bar "
                           "WHERE symbol=? AND trade_date=? AND data_version=?", (sym, d, DV))


# ---------------------------------------------------------------------------
# 1. 源分类是显式集合（不做字符串启发式）
# ---------------------------------------------------------------------------
def test_source_classes_are_explicit():
    assert "sina_raw" in RAW_SOURCES
    for s in ("eastmoney", "sina", "tencent", "baostock", "baostock_qfq"):
        assert s in ADJUSTED_SOURCES
    # 两类不相交
    assert not (ADJUSTED_SOURCES & RAW_SOURCES)
    # 未知源不属于任何一类（安全默认：只能同源更新）
    assert "tdx" not in ADJUSTED_SOURCES and "tdx" not in RAW_SOURCES


# ---------------------------------------------------------------------------
# 2. 闸门四条语义
# ---------------------------------------------------------------------------
def test_adjusted_overwrites_raw(store):
    store.upsert_bars([_bar(close=100.0)], DV, source="sina_raw")
    assert _one(store)["source"] == "sina_raw"
    store.upsert_bars([_bar(close=99.0)], DV, source="baostock_qfq")
    r = _one(store)
    assert r["close"] == pytest.approx(99.0)
    assert r["source"] == "baostock_qfq"        # source 跟着更新（否则下次闸门判断用旧标签）


def test_raw_cannot_overwrite_adjusted(store):
    store.upsert_bars([_bar(close=101.0)], DV, source="baostock_qfq")
    store.upsert_bars([_bar(close=88.0)], DV, source="sina_raw")
    r = _one(store)
    assert r["close"] == pytest.approx(101.0)   # 未被降级覆盖
    assert r["source"] == "baostock_qfq"


def test_raw_does_not_overwrite_other_raw(store):
    """同为不复权源、不同标签 → 不覆盖（原语义）。"""
    store.upsert_bars([_bar(close=50.0)], DV, source="sina_raw")
    # 造一个第二 raw 标签：不在集合里 → 按"未知源"处理，同样不该覆盖
    store.upsert_bars([_bar(close=40.0)], DV, source="sina_raw2")
    assert _one(store)["close"] == pytest.approx(50.0)


def test_adjusted_does_not_overwrite_other_adjusted(store):
    """不同源的调整版之间不互相覆盖（各自复权基准日不同）。"""
    store.upsert_bars([_bar(close=100.0)], DV, source="eastmoney")
    store.upsert_bars([_bar(close=101.5)], DV, source="baostock_qfq")
    r = _one(store)
    assert r["close"] == pytest.approx(100.0)
    assert r["source"] == "eastmoney"


def test_same_source_still_updates(store):
    store.upsert_bars([_bar(close=100.0)], DV, source="sina_raw")
    store.upsert_bars([_bar(close=100.8)], DV, source="sina_raw")
    assert _one(store)["close"] == pytest.approx(100.8)


def test_null_limit_does_not_overwrite_known(store):
    store.upsert_bars([_bar(close=10.0, limit_up=11.0)], DV, source="sina")
    store.upsert_bars([_bar(close=10.5, limit_up=None)], DV, source="sina")
    r = _one(store)
    assert r["close"] == pytest.approx(10.5)
    assert r["limit_up"] == pytest.approx(11.0)


def test_missing_row_still_inserted(store):
    """行不存在时任何源都能 INSERT（补缺失窗口的行为不变）。"""
    store.upsert_bars([_bar(close=7.0)], DV, source="sina_raw")
    assert _one(store)["close"] == pytest.approx(7.0)


# ---------------------------------------------------------------------------
# 3. 前复权轮转
# ---------------------------------------------------------------------------
def _seed_instruments(store, symbols):
    store.executemany(
        "INSERT OR REPLACE INTO instrument(symbol, name, board, list_date, delist_date, "
        "is_st, status) VALUES(?,?,?,?,?,?,?)",
        [(s, f"股票{s}", s[:3], None, None, 0, "active") for s in symbols])


def _fake_bs(monkeypatch, payload: dict[str, pd.DataFrame]):
    def _f(sym, start, end):
        df = payload.get(sym)
        return df if df is not None else pd.DataFrame()

    monkeypatch.setattr("aiq.data.baostock_client.fetch_daily", _f)


def _qfq_df(sym, dates, closes):
    return pd.DataFrame({
        "symbol": [sym] * len(dates), "trade_date": dates,
        "open": closes, "high": [c * 1.01 for c in closes],
        "low": [c * 0.99 for c in closes], "close": closes,
        "volume": [1e6] * len(dates), "amount": [None] * len(dates),
    })


def test_rotate_daily_bars_one_part_and_cursor(store, monkeypatch):
    syms = [f"60000{i}" for i in range(10)]
    _seed_instruments(store, syms)
    _fake_bs(monkeypatch, {s: _qfq_df(s, ["2026-10-21", "2026-10-22"], [10.0, 10.2])
                           for s in syms})
    st = incremental.rotate_daily_bars_qfq(store, "2026-10-22", parts=5, lookback_days=12)
    assert st["part"] == 0 and st["symbols"] == 2      # 10/5
    assert st["rows"] == 4                              # 2 只 × 2 日
    assert st["source"] == "baostock_qfq"
    cur = store.query_one("SELECT v FROM app_state WHERE k='bars_rotate_idx'")
    assert cur["v"] == "1"
    r = store.query_one("SELECT source FROM daily_bar WHERE symbol=? AND trade_date=?",
                        (syms[0], "2026-10-22"))
    assert r["source"] == "baostock_qfq"


def test_rotate_daily_bars_overwrites_sina_raw(store, monkeypatch):
    """轮转的核心目的：把不复权行换成前复权。"""
    _seed_instruments(store, ["600519"])
    store.upsert_bars([_bar("600519", "2026-10-22", 100.0)], DV, source="sina_raw")
    _fake_bs(monkeypatch, {"600519": _qfq_df("600519", ["2026-10-22"], [98.5])})
    st = incremental.rotate_daily_bars_qfq(store, "2026-10-22", parts=1, lookback_days=12)
    assert st["rows"] == 1
    r = _one(store)
    assert r["close"] == pytest.approx(98.5)
    assert r["source"] == "baostock_qfq"


def test_rotate_daily_bars_skips_bse(store, monkeypatch):
    """北交所没有可用的前复权源 → 显式跳过并计数（不静默、不算失败）。"""
    _seed_instruments(store, ["600519", "920000", "830799"])
    _fake_bs(monkeypatch, {"600519": _qfq_df("600519", ["2026-10-22"], [10.0])})
    st = incremental.rotate_daily_bars_qfq(store, "2026-10-22", parts=1, lookback_days=12)
    assert st["skipped_unsupported"] == 2
    assert st["symbols"] == 1 and st["rows"] == 1


def test_rotate_daily_bars_advances_cursor_on_failure(store, monkeypatch):
    syms = [f"60000{i}" for i in range(4)]
    _seed_instruments(store, syms)
    _fake_bs(monkeypatch, {})                     # 全空 → 全 failed
    st = incremental.rotate_daily_bars_qfq(store, "2026-10-22", parts=1, lookback_days=12)
    assert st["failed"] == 4 and st["rows"] == 0
    cur = store.query_one("SELECT v FROM app_state WHERE k='bars_rotate_idx'")
    assert cur["v"] == "0"                         # 失败也要推进，否则永久卡死同一批


def test_rotate_daily_bars_derives_limits_in_qfq_space(store, monkeypatch):
    """轮转写的是前复权价，参考价必须用**前复权昨收**推导（不能混价格空间）。"""
    _seed_instruments(store, ["600519"])
    # 库里已有一行前复权昨收 10.0（作为窗口首根的 prev_close）
    store.upsert_bars([_bar("600519", "2026-10-21", 10.0)], DV, source="baostock_qfq")
    _fake_bs(monkeypatch, {"600519": _qfq_df("600519", ["2026-10-22"], [10.5])})
    incremental.rotate_daily_bars_qfq(store, "2026-10-22", parts=1, lookback_days=12)
    r = _one(store)
    assert r["limit_up"] == pytest.approx(round(10.0 * 1.10, 2))   # 主板 10%
    assert r["limit_up"] != pytest.approx(round(10.5 * 1.10, 2))


def test_update_daily_bars_calls_rotation(store, monkeypatch):
    """日更入口默认串上轮转（每日 1/5 收敛），且轮转失败不影响日更返回值。"""
    called = {}

    def _boom(*a, **kw):
        called["hit"] = True
        raise RuntimeError("rotate failed")

    monkeypatch.setattr(incremental, "rotate_daily_bars_qfq", _boom)

    class _P:
        def daily_hist(self, sym, start, end):
            return pd.DataFrame()

    n = incremental.update_daily_bars(store, _P(), ["600519"], DV, workers=1)
    assert called.get("hit") is True            # 被调用
    assert n == 0                               # 轮转异常被吞掉，日更正常返回
