"""2026-10-29：daily_bar.amount 未知不得覆盖已知（sina 日更不带 amount → 曾把回填值清零）。"""
from __future__ import annotations

import pytest


def _row(amount):
    return {"symbol": "600000", "trade_date": "2026-10-28", "open": 10.0,
            "high": 11.0, "low": 9.0, "close": 10.5, "volume": 1000.0,
            "amount": amount, "limit_up": None, "limit_down": None,
            "suspended": 0}


def test_null_amount_does_not_overwrite_known(store):
    store.upsert_bars([_row(123.0)], "v1", source="sina_raw")
    store.upsert_bars([_row(None)], "v1", source="sina_raw")
    got = store.query_one(
        "SELECT amount FROM daily_bar WHERE symbol=? AND trade_date=? AND data_version=?",
        ("600000", "2026-10-28", "v1"))
    assert float(got["amount"]) == pytest.approx(123.0)


def test_known_amount_still_updates(store):
    store.upsert_bars([_row(123.0)], "v1", source="sina_raw")
    store.upsert_bars([_row(456.0)], "v1", source="sina_raw")
    got = store.query_one(
        "SELECT amount FROM daily_bar WHERE symbol=? AND trade_date=? AND data_version=?",
        ("600000", "2026-10-28", "v1"))
    assert float(got["amount"]) == pytest.approx(456.0)
