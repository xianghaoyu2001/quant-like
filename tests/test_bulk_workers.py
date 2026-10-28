"""compute_features_bulk 多进程（Windows spawn 可 pickle）+ bt_data workers 透传。

2026-10-28（P1c）：旧实现把并行分块任务 _chunk_task 定义在 compute_features_bulk
内部（局部函数）→ Windows spawn 无法 pickle → workers>1 必 BrokenProcessPool；
且 prepare_bt_data 从不传 workers（回测特征恒单线程）。本测试锁住两处修复：
  1) 任务函数模块级且可 pickle；workers=2 与 workers=1 结果逐位相等；
  2) prepare_bt_data 从 cfg.ml.feature_workers 取并行度，默认 0=串行（None）。
"""

from __future__ import annotations

import os
import pickle

# 16GB 本机：进程池 worker 重新 import numpy 时默认 16 线程会抢爆 OpenBLAS 内存
# （实测 alloc failed → BrokenProcessPool）；子进程继承该 env，先压到 1 线程。
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
           "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import pandas as pd

from aiq.features.pipeline import _bulk_chunk_task, compute_features_bulk


def _synth_market(n_sym: int = 6, n_days: int = 200) -> tuple[dict, pd.DataFrame]:
    """合成 n_sym 只股票 + 指数 000300 的日线（列集与 conftest.synth_bars 一致）。"""
    rng = np.random.default_rng(20261028)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    out: dict[str, pd.DataFrame] = {}
    for k in range(n_sym):
        sym = f"60{k:04d}"
        price = 100 * np.cumprod(1 + rng.normal(0, 0.02, len(dates)))
        out[sym] = pd.DataFrame({
            "symbol": sym,
            "trade_date": [d.strftime("%Y-%m-%d") for d in dates],
            "open": price * 0.999, "high": price * 1.01, "low": price * 0.99,
            "close": price,
            "volume": rng.uniform(1e6, 5e6, len(dates)),
            "amount": None,
            "limit_up": price * 1.1, "limit_down": price * 0.9,
            "suspended": 0,
        })
    idx = out[next(iter(out))].copy()
    idx["symbol"] = "000300"
    return out, idx[["symbol", "trade_date", "close"]]


def test_bulk_chunk_task_is_module_level_and_picklable():
    """spawn 子进程按 模块.qualname 导入任务函数 → 必须模块级且可 pickle。"""
    assert _bulk_chunk_task.__module__ == "aiq.features.pipeline"
    assert "." not in _bulk_chunk_task.__qualname__, \
        "任务函数不能是局部函数（spawn 无法导入）"
    assert pickle.loads(pickle.dumps(_bulk_chunk_task)) is _bulk_chunk_task


def test_workers_2_equals_workers_1():
    """workers=2（真进程池）与 workers=1（串行）产物逐位相等。"""
    bars, idx = _synth_market()
    one = compute_features_bulk(bars, {}, "test", index_bars=idx, workers=1)
    two = compute_features_bulk(bars, {}, "test", index_bars=idx, workers=2)
    assert not one.empty and len(one) == len(two)
    pd.testing.assert_frame_equal(one, two)


class _FakeStore:
    """prepare_bt_data 的最小 store：instrument 列表 + 其余批量接口空返回。"""

    def query(self, sql, params=()):  # noqa: ARG002
        if "FROM instrument" in sql:
            return [{"symbol": "600000"}, {"symbol": "600001"}]
        return []

    def load_fundamentals_many(self, *a, **kw):  # noqa: ARG002
        return {}

    def load_bars(self, *a, **kw):  # noqa: ARG002
        return []

    def load_valuation_many(self, *a, **kw):  # noqa: ARG002
        return {}


def _call_prepare(monkeypatch, cfg):
    import aiq.features.pipeline as fp
    import aiq.pipeline.bt_data as btd

    captured: dict = {}

    def _fake_bulk(*a, **kw):
        captured["workers"] = kw.get("workers")
        return pd.DataFrame({"symbol": ["600000"], "date": ["2025-01-02"],
                             "close": [10.0]})

    monkeypatch.setattr(btd, "_load_bars", lambda *a, **kw: {"600000": None})
    monkeypatch.setattr(btd, "compute_features_bulk", _fake_bulk)
    monkeypatch.setattr(btd, "load_sentiment_by_date", lambda *a, **kw: {})
    monkeypatch.setattr(btd, "build_market_state", lambda *a, **kw: {})
    monkeypatch.setattr(btd, "load_industry_map", lambda *a, **kw: {})
    monkeypatch.setattr(fp, "build_industry_momentum", lambda *a, **kw: {})
    monkeypatch.setattr(fp, "build_industry_state", lambda *a, **kw: {})
    btd.prepare_bt_data(_FakeStore(), cfg, "2025-01-02", "2025-01-03", "v1",
                        tag="test", include_benchmark=False)
    return captured


def test_prepare_bt_data_passes_feature_workers(monkeypatch):
    """默认 0 → 串行（workers=None）；配置 N → 透传 N。"""
    assert _call_prepare(monkeypatch, {"ml": {}})["workers"] is None
    assert _call_prepare(monkeypatch, {"ml": {"feature_workers": 0}})[
        "workers"] is None
    assert _call_prepare(monkeypatch, {"ml": {"feature_workers": 2}})[
        "workers"] == 2