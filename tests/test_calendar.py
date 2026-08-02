"""交易日历缓存刷新测试（P2-7）。"""

from __future__ import annotations

import json
import os
import time

from aiq.common import calendar as cal


class _FakeClient:
    def __init__(self, dates):
        self._dates = dates

    def get_trade_calendar(self):
        return self._dates


def _write_cache(tmp_path, dates, age_days: float) -> os.PathLike:
    p = tmp_path / "trade_calendar.json"
    p.write_text(json.dumps(dates), encoding="utf-8")
    old = time.time() - age_days * 86400
    os.utime(p, (old, old))
    return p


def test_stale_cache_refreshes(tmp_path, monkeypatch):
    """缓存超 7 天 → 重新抓取。"""
    p = _write_cache(tmp_path, ["2024-01-01"], age_days=30)
    monkeypatch.setattr(cal, "AkshareClient", lambda: _FakeClient(["2025-01-01"]))
    monkeypatch.setattr(cal, "_cache_path", lambda: p)
    monkeypatch.setattr(cal, "_CACHE", None)
    monkeypatch.setattr(cal, "_CACHE_MTIME", None)
    assert cal._load_or_fetch() == ["2025-01-01"]


def test_fresh_cache_not_refreshed(tmp_path, monkeypatch):
    """缓存 1 天内 → 直接用旧缓存，不抓取。"""
    p = _write_cache(tmp_path, ["2024-01-01"], age_days=1)
    called = []

    class _F:
        def get_trade_calendar(self):
            called.append(1)
            return ["2025-01-01"]

    monkeypatch.setattr(cal, "AkshareClient", lambda: _F())
    monkeypatch.setattr(cal, "_cache_path", lambda: p)
    monkeypatch.setattr(cal, "_CACHE", None)
    monkeypatch.setattr(cal, "_CACHE_MTIME", None)
    assert cal._load_or_fetch() == ["2024-01-01"]
    assert called == []


def test_fetch_failure_falls_back_to_old(tmp_path, monkeypatch):
    """抓取失败（断网）→ 回退旧缓存不抛异常。"""
    p = _write_cache(tmp_path, ["2024-01-01"], age_days=30)

    def _boom():
        raise RuntimeError("net down")

    monkeypatch.setattr(cal, "AkshareClient", lambda: _FakeClient(_boom()))
    monkeypatch.setattr(cal, "_cache_path", lambda: p)
    monkeypatch.setattr(cal, "_CACHE", None)
    monkeypatch.setattr(cal, "_CACHE_MTIME", None)
    assert cal._load_or_fetch() == ["2024-01-01"]


def test_next_trade_date_max_days(tmp_path, monkeypatch):
    """next_trade_date 上限可配：max_days 不足时抛错，足够时命中。"""
    p = _write_cache(tmp_path, ["2024-01-03"], age_days=1)
    monkeypatch.setattr(cal, "_cache_path", lambda: p)
    monkeypatch.setattr(cal, "_CACHE", None)
    monkeypatch.setattr(cal, "_CACHE_MTIME", None)
    import pytest
    with pytest.raises(RuntimeError):
        cal.next_trade_date("2024-01-01", max_days=1)   # 只查 01-02，未命中
    assert cal.next_trade_date("2024-01-01", max_days=2).isoformat() == "2024-01-03"
