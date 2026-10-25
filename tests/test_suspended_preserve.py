"""P2-4 回归锁：`suspended` 未知不得覆盖已知。

旧实现 `suspended=excluded.suspended` 无条件覆盖，且把"未提供"变成 0 →
一个不带停牌信息的源（如 sina_raw）会把 derive_suspended_series 修正过的
8,006 行真停牌清零，影响停牌过滤与 ST 5% 涨跌停档位判定。
"""

from __future__ import annotations


def _row(symbol="600519", date="2026-10-23", close=10.0, **kw):
    base = {"symbol": symbol, "trade_date": date, "open": close, "high": close,
            "low": close, "close": close, "volume": 1000.0, "amount": 1e4}
    base.update(kw)
    return base


def _susp(store, symbol="600519", date="2026-10-23"):
    r = store.query_one(
        "SELECT suspended FROM daily_bar WHERE symbol=? AND trade_date=? "
        "AND data_version='v1'", (symbol, date))
    return r["suspended"] if r else None


def test_missing_suspended_preserves_known_value(store):
    """先写入 suspended=1，再用不带该字段的行覆盖 → 必须保持 1。"""
    store.upsert_bars([_row(suspended=1)], "v1", source="baostock_qfq")
    assert _susp(store) == 1
    store.upsert_bars([_row()], "v1", source="baostock_qfq")   # 无 suspended 字段
    assert _susp(store) == 1, "缺失的 suspended 把已知的 1 冲成了 0（P2-4 复发）"


def test_explicit_zero_suspended_still_overwrites(store):
    """明确给 0（复牌）时必须覆盖——不能把修复做成"永不更新"。"""
    store.upsert_bars([_row(suspended=1)], "v1", source="baostock_qfq")
    store.upsert_bars([_row(suspended=0)], "v1", source="baostock_qfq")
    assert _susp(store) == 0
