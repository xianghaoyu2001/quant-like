"""E 项回归（2026-08-16）：特征增量追加 == 全量重算。

compute_features_cached 的增量路径（缓存已算日期、新日期用尾部
min_new+250 根窗口重算）必须与"对新数据全量重算"逐列一致——这是
每日重训正确性的地基（改特征代码才触发全量重算，日常永远走增量）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aiq.features.pipeline import compute_features_cached

_DATES = pd.bdate_range("2024-01-02", periods=620).strftime("%Y-%m-%d").tolist()


def _mk_bars(n_syms: int = 3, extra: int = 0) -> dict[str, pd.DataFrame]:
    # 每 symbol × 每序列独立种子：保证 extra=0/20 两次调用的前 620 根逐值一致
    # （共享 rng 时批量抽取的流位置随 size 变化，后续序列前缀不稳定）
    out = {}
    for i in range(n_syms):
        sym = f"6001{i:02d}"
        n = len(_DATES) + extra
        rets = np.random.default_rng(100 + i).normal(0.0005, 0.02, n)
        price = 20 * np.cumprod(1 + rets)
        volume = np.random.default_rng(200 + i).uniform(1e6, 5e6, n)
        d = _DATES + pd.bdate_range(
            pd.Timestamp(_DATES[-1]) + pd.Timedelta(days=1), periods=extra
        ).strftime("%Y-%m-%d").tolist() if extra else _DATES
        out[sym] = pd.DataFrame({
            "symbol": sym, "trade_date": d,
            "open": price * 0.999, "high": price * 1.01, "low": price * 0.99,
            "close": price, "volume": volume,
            "amount": None, "limit_up": None, "limit_down": None, "suspended": 0,
        })
    return out


def _index(bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
    # 固定种子累积路径（前缀稳定——linspace 端点随长度变化会让 f_rel_* 全列漂移）
    d = next(iter(bars.values()))["trade_date"]
    r = np.random.default_rng(999).normal(0.0004, 0.005, len(d))
    return pd.DataFrame({"trade_date": d, "close": 4000 * np.cumprod(1 + r)})


def test_incremental_append_equals_full_recompute(tmp_path):
    bars = _mk_bars()
    idx = _index(bars)
    # 1) 全量（冷缓存）
    full1 = compute_features_cached(bars, {}, tmp_path / "a.pkl",
                                    index_bars=idx, feature_version="t")
    assert not full1.empty
    # 2) 追加 20 日 → 增量（命中缓存）
    bars2 = _mk_bars(extra=20)
    idx2 = _index(bars2)
    incr = compute_features_cached(bars2, {}, tmp_path / "a.pkl",
                                   index_bars=idx2, feature_version="t")
    # 3) 同样数据全量（冷缓存）
    full2 = compute_features_cached(bars2, {}, tmp_path / "b.pkl",
                                    index_bars=idx2, feature_version="t")
    assert incr[["symbol", "date"]].merge(
        full2[["symbol", "date"]], on=["symbol", "date"]).shape[0] == len(full2)

    fcols = [c for c in full2.columns if c.startswith("f_")
             and c not in ("f_date", "f_industry_code")]
    m = incr.merge(full2, on=["symbol", "date"], suffixes=("_i", "_f"))
    for c in fcols:
        a = pd.to_numeric(m[f"{c}_i"], errors="coerce")
        b = pd.to_numeric(m[f"{c}_f"], errors="coerce")
        same = (np.isclose(a, b, rtol=1e-5, atol=1e-7, equal_nan=True))
        assert bool(same.all()), f"增量与全量不一致：{c}（{int((~same).sum())} 行分歧）"


def test_incremental_skips_cached_dates(tmp_path):
    """无新数据 → 增量路径零新增行（缓存文件内容不变，秒级返回）。"""
    import time
    bars = _mk_bars(n_syms=2)
    idx = _index(bars)
    compute_features_cached(bars, {}, tmp_path / "c.pkl",
                            index_bars=idx, feature_version="t")
    t0 = time.time()
    again = compute_features_cached(bars, {}, tmp_path / "c.pkl",
                                    index_bars=idx, feature_version="t")
    dt = time.time() - t0
    assert not again.empty
    assert dt < 30, f"缓存全命中应秒级，实际 {dt:.1f}s"
