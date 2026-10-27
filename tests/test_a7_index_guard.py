# -*- coding: utf-8 -*-
"""A7 回归锁：基准指数 / 个股代码撞车防护（2026-10-27 审计 t1 报告 A7）。

## 背景

backtest.benchmark 在 config 里只是字符串。历史上配过 000688（=国城矿业个股）；
生产库实测 2026-10-27：000905=厦门港务、000852=石化机械，**都是 instrument 在册、
有成交量的个股**；而唯一真指数 000300 不在 instrument 表（指数不是股票）。
不校验就把撞码代码当基准 → 回测拿个股 K 线算"指数基准收益"，超额收益/牛熊分段
全部失真且无任何报错。

## 锁定的行为

1. is_index_symbol：instrument 无该 code → 指数（生产 000300）；instrument 在册
   但 volume/amount 全恒 0/NaN → 指数（长期无成交不可当基准）；在册且有量 → 个股
   （000905/000852 必须被判为个股）。
2. resolve_benchmark：命中个股 → 回退 000300 且 **logger.error 不静默**；
   真指数 → 原样通过且 reason 为空；库内 0 行 → 回退并说明"无行情"；
   配置为空 → 用默认 000300；fallback 也不可用 → 仍返回 fallback 并注明。
3. 校验器自身查询失败 → 不阻断回测（原样返回配置值），避免把防呆变成新故障点。
4. 接线回归锁：pipeline/backtest.py 与 backtest/scan.py 的基准取数必须走
   resolve_benchmark（防止以后又被改回 `bars_by_symbol.get(cfg[...])`）。
"""

from __future__ import annotations

import inspect
import logging

import pandas as pd
import pytest

from aiq.data.index_guard import (DEFAULT_BENCHMARK, is_index_symbol,
                                  resolve_benchmark)

DV = "v1"
LOGGER = "aiq.data.index_guard"


# ---------------------------------------------------------------------------
# 种子数据
# ---------------------------------------------------------------------------
def _seed_instrument(store, symbol: str, name: str = "测试股") -> None:
    store.execute(
        "INSERT OR REPLACE INTO instrument(symbol, name, board, list_date, "
        "delist_date, is_st, status) VALUES(?,?,?,?,?,?,?)",
        (symbol, name, symbol[:3], None, None, 0, "active"))


def _seed_bars(store, symbol: str, n: int = 5, volume=1e6, amount=1e8,
               close=10.0, start: str = "2026-10-01") -> None:
    dates = pd.bdate_range(start, periods=n).strftime("%Y-%m-%d")
    rows = [{"symbol": symbol, "trade_date": d, "open": close,
             "high": close * 1.01, "low": close * 0.99, "close": close,
             "volume": volume, "amount": amount,
             "limit_up": None, "limit_down": None, "suspended": 0}
            for d in dates]
    store.upsert_bars(rows, DV, source="eastmoney")


def _seed_bench_000300(store, n: int = 5, volume=0.0) -> None:
    """生产口径：000300 有行情但**不在 instrument**（指数不是股票）。"""
    _seed_bars(store, "000300", n=n, volume=volume, amount=None, close=3500.0)


def _errors(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]


# ---------------------------------------------------------------------------
# 1. is_index_symbol 判定
# ---------------------------------------------------------------------------
def test_real_index_000300_detected(store):
    """生产实况：000300 有 1,289 行行情但不在 instrument 表 → 指数。"""
    _seed_bench_000300(store, n=5)
    assert is_index_symbol(store, "000300") is True


def test_real_index_with_volume_detected(store):
    """生产探针实测：000300 的行 volume>0（指数成交量），仍须判为指数。"""
    _seed_bench_000300(store, n=5, volume=1e9)
    assert is_index_symbol(store, "000300") is True


@pytest.mark.parametrize("sym", ["000905", "000852"])
def test_stock_with_volume_is_not_index(store, sym):
    """审计 A7 核心：000905/000852 是 instrument 在册且有成交量的个股。"""
    _seed_instrument(store, sym)
    _seed_bars(store, sym, volume=1e6, amount=1e8)
    assert is_index_symbol(store, sym) is False


def test_zero_volume_rows_treated_as_index(store):
    """在册但 volume/amount 长期恒 0/NaN → 指数/不可交易（当基准同样不安全）。"""
    _seed_instrument(store, "000016")
    _seed_bars(store, "000016", n=6, volume=0.0, amount=None)
    assert is_index_symbol(store, "000016") is True


def test_unknown_code_detected_as_index(store):
    """instrument 无该 code 且库内 0 行（如 399006）→ 按指数/不可交易处理。"""
    assert is_index_symbol(store, "399006") is True


def test_empty_symbol_is_not_index(store):
    assert is_index_symbol(store, "") is False
    assert is_index_symbol(store, None) is False


# ---------------------------------------------------------------------------
# 2. resolve_benchmark 三种核心分支
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("sym", ["000905", "000852"])
def test_resolve_falls_back_when_configured_stock(store, caplog, sym):
    """命中个股 → 回退 000300 + logger.error 不静默。"""
    caplog.set_level(logging.ERROR, logger=LOGGER)
    _seed_instrument(store, sym)
    _seed_bars(store, sym, volume=1e6, amount=1e8)
    _seed_bench_000300(store)

    got, reason = resolve_benchmark(store, sym)
    assert got == "000300"
    assert "个股" in reason and "回退" in reason, reason
    errs = _errors(caplog)
    assert any(sym in m for m in errs), f"回退未记 ERROR（不静默要求）: {errs}"


def test_resolve_passes_real_index(store, caplog):
    """真指数可用 → 原样通过、reason 为空、无 ERROR。"""
    caplog.set_level(logging.ERROR, logger=LOGGER)
    _seed_bench_000300(store)
    got, reason = resolve_benchmark(store, "000300")
    assert got == "000300"
    assert reason == ""
    assert _errors(caplog) == []


def test_resolve_falls_back_when_code_missing(store, caplog):
    """库内无该 code（0 行行情）→ 回退 000300 并说明"无行情"。"""
    caplog.set_level(logging.ERROR, logger=LOGGER)
    _seed_bench_000300(store)
    got, reason = resolve_benchmark(store, "399006")
    assert got == "000300"
    assert "0 行" in reason and "回退" in reason, reason
    assert any("399006" in m for m in _errors(caplog))


def test_resolve_empty_uses_default(store):
    _seed_bench_000300(store)
    assert resolve_benchmark(store, "") == ("000300", "")
    assert resolve_benchmark(store, None) == ("000300", "")
    assert resolve_benchmark(store, 300) == ("000300", "")   # YAML 写成数字也能归一化


def test_resolve_fallback_unusable_still_returns_fallback(store, caplog):
    """配置与回退都不可用 → 仍返回 000300（引擎可兜底）但 reason 必须注明。"""
    caplog.set_level(logging.ERROR, logger=LOGGER)
    got, reason = resolve_benchmark(store, "000905")
    assert got == "000300"
    assert "也不可用" in reason, reason
    assert _errors(caplog)


def test_resolve_same_code_as_fallback_notes_no_escape(store, caplog):
    """配置就是 000300 且库内 0 行 → 无路可退，reason 注明"同码"。"""
    caplog.set_level(logging.ERROR, logger=LOGGER)
    got, reason = resolve_benchmark(store, "000300")
    assert got == "000300"
    assert "同码" in reason, reason
    assert _errors(caplog)


# ---------------------------------------------------------------------------
# 3. 防呆不得变成新单点故障：查询失败不阻断
# ---------------------------------------------------------------------------
def test_query_failure_does_not_block_backtest():
    class _BrokenStore:
        def query_one(self, sql, params=()):
            raise RuntimeError("db down")

    got, reason = resolve_benchmark(_BrokenStore(), "000905")
    assert got == "000905" and reason == ""
    assert is_index_symbol(_BrokenStore(), "000905") is False


# ---------------------------------------------------------------------------
# 4. 接线回归锁（pipeline/backtest.py + backtest/scan.py）
# ---------------------------------------------------------------------------
def test_call_sites_use_resolve_benchmark():
    """两处基准取数必须走 resolve_benchmark，防止改回直接读 config 字符串。"""
    from aiq.backtest import scan
    from aiq.pipeline import backtest as bt_pipeline

    bt_src = inspect.getsource(bt_pipeline._run_offline_backtest_impl)
    assert "resolve_benchmark" in bt_src
    assert 'bars_by_symbol.get(cfg["backtest"]["benchmark"])' not in bt_src
    scan_src = inspect.getsource(scan.scan_strategy)
    assert "resolve_benchmark" in scan_src
    assert 'bars_by_symbol.get(c["backtest"]["benchmark"])' not in scan_src


def test_default_benchmark_constant_matches_config_schema():
    """DEFAULT_BENCHMARK 与 config_schema 的默认 benchmark 必须同源。"""
    from aiq.config_schema import BacktestConfig
    assert DEFAULT_BENCHMARK == BacktestConfig().benchmark
