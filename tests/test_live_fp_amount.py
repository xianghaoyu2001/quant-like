"""2026-10-29：实盘特征缓存指纹必须对 daily_bar.amount 缺失数敏感。

事故：指纹只含 COUNT(*)+MAX(date)，amount 回填/被日更清零只改内容 → 指纹不变
→ 命中陈旧缓存，f_amt_z20/60 整列 NaN 被训练均值填充。
"""
from __future__ import annotations


class FakeStore:
    def __init__(self, nulls: int):
        self.nulls = nulls

    def query_one(self, sql, params=()):
        if "daily_bar" in sql and "amount IS NULL" in sql:
            return {"n": 100, "mx": "2026-10-29", "x": self.nulls}
        if "daily_bar" in sql:
            return {"n": 100, "mx": "2026-10-29"}
        return {"n": 10, "mx": "2026-10-29"}


def _fp(monkeypatch, nulls: int) -> str:
    import aiq.features.pipeline as P
    monkeypatch.setattr(P, "live_source_hints", lambda store: None)
    P._LIVE_FP_MEMO.clear()
    return P.live_feature_fingerprint(FakeStore(nulls), "v1", asof="2026-10-29")


def test_fingerprint_changes_with_amount_null_count(monkeypatch):
    fp_ok = _fp(monkeypatch, 0)
    fp_bad = _fp(monkeypatch, 5200)
    assert fp_ok != fp_bad


def test_fingerprint_stable_for_same_content(monkeypatch):
    a = _fp(monkeypatch, 42)
    b = _fp(monkeypatch, 42)
    assert a == b
