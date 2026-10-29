"""2026-10-29 数据治理：amount 覆盖率守门与回填。"""
from __future__ import annotations

import pandas as pd
import pytest


class FakeStore:
    def __init__(self, coverage, missing=None):
        self.coverage = coverage      # list of dict(trade_date, n, nulls)
        self.missing = missing or {}  # date -> [symbols]
        self.updated = []
        self.app = {}

    def query(self, sql, params=()):
        q = " ".join(sql.split())
        if "GROUP BY trade_date" in q:
            return self.coverage[: int(params[1])]
        if "SELECT symbol FROM daily_bar" in q:
            return [{"symbol": s} for s in self.missing.get(params[1], [])]
        return []

    def executemany(self, sql, rows):
        self.updated.extend(rows)

    def execute(self, sql, params=()):
        q = " ".join(sql.split())
        if q.startswith("DELETE FROM app_state"):
            self.app.pop("amount_stale", None)
        elif "amount_stale" in q:
            self.app["amount_stale"] = params[0]


def test_check_amount_coverage_ratio():
    from aiq.data.amount_guard import check_amount_coverage
    st = FakeStore([
        {"trade_date": "2026-10-28", "n": 100, "nulls": 100},
        {"trade_date": "2026-10-27", "n": 100, "nulls": 2},
    ])
    cov = check_amount_coverage(st, "v1", days=2)
    assert cov["2026-10-28"]["ok"] is False
    assert cov["2026-10-28"]["ratio"] == 0.0
    assert cov["2026-10-27"]["ok"] is True
    assert cov["2026-10-27"]["ratio"] == pytest.approx(0.98)


def test_backfill_only_updates_null_rows(monkeypatch):
    import aiq.data.amount_guard as ag
    st = FakeStore([], missing={"2026-10-28": ["600000", "000001"]})

    def fake_fetch(sym, s, e):
        return pd.DataFrame({"symbol": [sym], "amount": [1234.0]})

    monkeypatch.setattr("aiq.data.baostock_client.fetch_daily", fake_fetch)
    n = ag.backfill_amount(st, "v1", ["2026-10-28"])
    assert n == 2
    assert len(st.updated) == 2
    # 元组顺序: (amount, symbol, date, data_version)
    assert st.updated[0][0] == 1234.0 and st.updated[0][3] == "v1"


def test_ensure_backfills_and_clears_flag(monkeypatch):
    import aiq.data.amount_guard as ag
    st = FakeStore([
        {"trade_date": "2026-10-28", "n": 100, "nulls": 100},
        {"trade_date": "2026-10-27", "n": 100, "nulls": 1},
    ])
    called = {}

    def fake_backfill(store, dv, dates):
        called["dates"] = list(dates)
        return 100

    monkeypatch.setattr(ag, "backfill_amount", fake_backfill)
    # 第一次检查返回不健康、回填后复查返回健康
    calls = {"n": 0}

    def fake_cov(store, dv, days=3):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"2026-10-28": {"n": 100, "nulls": 100, "ratio": 0.0, "ok": False}}
        return {"2026-10-28": {"n": 100, "nulls": 0, "ratio": 1.0, "ok": True}}

    monkeypatch.setattr(ag, "check_amount_coverage", fake_cov)
    ag.ensure_amount_coverage(st, "v1", days=2)
    assert called.get("dates") == ["2026-10-28"]
    assert "amount_stale" not in st.app


def test_ensure_noop_when_healthy(monkeypatch):
    import aiq.data.amount_guard as ag
    st = FakeStore([{"trade_date": "2026-10-28", "n": 100, "nulls": 1}])
    monkeypatch.setattr(ag, "backfill_amount",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("不应回填")))
    cov = ag.ensure_amount_coverage(st, "v1", days=1)
    assert cov["2026-10-28"]["ok"] is True
