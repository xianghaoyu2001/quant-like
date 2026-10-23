"""取数窗口测试（周期 OOM 根治回归）。

一、bars_bulk_map 取数窗口（2026-09-16）：
背景：原实现不传 start → load_bars_many 拉取**全部历史**（生产库 5535 只 ×
1377 行 ≈ 760 万行 list[dict]），16GB 机器上前台占用偏多时周期特征阶段
MemoryError → 周期 error → 巡检每分钟告警轰炸。

本测试锁定两点：
1. lookback_days 生效（不回全历史，加载行数随窗口收敛）；
2. **值不变**：窗口内（≥310 交易日）算出的特征与全历史口径一致
   （特征最长窗口 f_dist_high_250 = 250 日 + 前置丢弃 ~60 行）。

二、daily_valuation 取数窗口（2026-10-22，审计 E P0-1）：
FeatureStage 的 load_valuation_many 与 _build_ind_state 的 pb 分位原来都无窗口
（生产 6,560,728 行，单周期 GB 级）→ 现在必须带 [asof-N, asof] 窗口，
且**上界必须是 asof**（不是 wall-clock today，防未来函数）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aiq.data.point_in_time import PointInTimeView


class _FakeStore:
    """最小 store：提供 load_bars_many（记录 start 参数）+ data_version 依赖。"""

    def __init__(self, n_rows: int = 800) -> None:
        self.n_rows = n_rows
        self.calls: list[dict] = []

    def load_bars_many(self, symbols, data_version, start=None, end=None):
        self.calls.append({"start": start, "end": end})
        dates = pd.bdate_range("2023-01-02", periods=self.n_rows)
        if start:
            dates = dates[dates >= pd.Timestamp(start)]
        out = {}
        for s in symbols:
            base = 10.0 + (hash(s) % 50)
            # close 由**日期**决定（非行号），确保按 start 截取后近端值不变——
            # 与真实行情一致（某日的收盘价不因查询起点改变）
            out[s] = [
                {"symbol": s, "trade_date": d.strftime("%Y-%m-%d"),
                 "open": base, "high": base * 1.01, "low": base * 0.99,
                 "close": base + (d.day % 5) * 0.1, "volume": 1000 + d.day,
                 "amount": 1e6, "data_version": data_version}
                for d in dates
            ]
        return out


def test_lookback_days_passed_to_store():
    """lookback_days 必须转换为 start 传给 load_bars_many（不再全量拉取）。"""
    store = _FakeStore()
    view = PointInTimeView(store, pd.Timestamp("2026-09-15 15:00"), "v1")
    view.bars_bulk_map(["000001", "600000"], lookback_days=600)
    assert store.calls, "未调用 load_bars_many"
    start = store.calls[0]["start"]
    assert start is not None, "start 未透传 —— 仍会拉全历史（OOM 风险）"
    # 600 自然日前 = 2026-09-15 - 600d = 2025-01-23
    expect = (pd.Timestamp("2026-09-15") - pd.Timedelta(days=600)).strftime("%Y-%m-%d")
    assert start == expect


def test_shorter_window_keeps_recent_bars():
    """窗口内最近 K 根 bar 必须与全窗口一致（保证特征无变化）。"""
    store = _FakeStore(n_rows=1500)
    view = PointInTimeView(store, pd.Timestamp("2026-09-15 15:00"), "v1")
    wide = view.bars_bulk_map(["000001"], lookback_days=100000)
    narrow = view.bars_bulk_map(["000001"], lookback_days=600)
    assert "000001" in wide and "000001" in narrow
    a = wide["000001"]["close"].to_numpy()
    b = narrow["000001"]["close"].to_numpy()
    # 窗口更短 → 行数更少，但尾部（决定特征的近端）必须逐点一致
    assert len(b) < len(a)
    k = min(len(b), 310)
    assert np.allclose(a[-k:], b[-k:]), "近端 bar 不一致 —— 特征会漂移"
    # 且尾部每点的日期也对齐（防错位）
    assert wide["000001"]["trade_date"].iloc[-k:].tolist() == \
        narrow["000001"]["trade_date"].iloc[-k:].tolist()


# ---------------------------------------------------------------------------
# 估值/行业状态取数窗口（P0-1，2026-10-22 审计 E §4/§6）
# ---------------------------------------------------------------------------
# 生产 daily_valuation 6,560,728 行：FeatureStage 的 load_valuation_many **无窗口**
# → 6.55M 行整表进内存（≈4.8GB）；_build_ind_state 的 pb 全见行**无窗口** → 再
# ≈1.1GB。两处都必须带 [asof-N, asof] 窗口，且上界必须是 asof（不是 wall-clock
# today，否则凌晨 force 周期/asof 回退时会引入未来行 = 未来函数）。

_ASOF = pd.Timestamp("2026-09-30 15:00")


def _val_rows() -> list[dict]:
    return [
        {"symbol": "600000", "trade_date": "2026-09-29", "pb_mrq": 1.2},
        {"symbol": "600000", "trade_date": "2026-09-30", "pb_mrq": 1.3},
        {"symbol": "600001", "trade_date": "2026-09-30", "pb_mrq": 0.9},
    ]


class _FakeValStore:
    """最小 store：可切换 load_valuation_many 是否支持 start/end（数据层双态）。"""

    def __init__(self, supports_window: bool = True) -> None:
        self.supports_window = supports_window
        self.calls: list[dict] = []
        self.queries: list[tuple[str, tuple]] = []

    def load_valuation_many(self, symbols, data_version, start=None, end=None):
        if not self.supports_window:
            raise TypeError("load_valuation_many() got an unexpected keyword argument 'start'")
        self.calls.append({"symbols": list(symbols), "dv": data_version,
                           "start": start, "end": end})
        out: dict[str, list[dict]] = {s: [] for s in symbols}
        for r in _val_rows():
            if r["symbol"] in out:
                out[r["symbol"]].append(r)
        return out

    def query(self, sql, params=()):
        self.queries.append((sql, tuple(params)))
        if "FROM instrument" in sql:
            return [{"symbol": "600000", "industry": "银行"},
                    {"symbol": "600001", "industry": "银行"}]
        if "FROM daily_bar" in sql:
            dates = pd.bdate_range(end="2026-09-30", periods=80)
            return [{"symbol": s, "trade_date": d.strftime("%Y-%m-%d"),
                     "close": 10.0 + i}
                    for s in ("600000", "600001")
                    for i, d in enumerate(dates)]
        if "FROM daily_valuation" in sql:
            return _val_rows()
        return []


def test_valuation_load_passes_asof_window():
    """load_valuation_many 必须收到 [asof-120d, asof] 窗口（不再全表拉取）。"""
    from aiq.pipeline.stages.features import (FeatureStage,  # noqa: F401
                                              _load_valuation_window)
    store = _FakeValStore(supports_window=True)
    ctx = type("C", (), {"store": store, "universe": ["600000", "600001"]})()
    out = _load_valuation_window(ctx, _ASOF)
    assert store.calls, "未带窗口调用 load_valuation_many"
    c = store.calls[0]
    assert c["start"] == (pd.Timestamp("2026-09-30") - pd.Timedelta(days=120)) \
        .strftime("%Y-%m-%d")
    assert c["end"] == "2026-09-30", "窗口上界必须是 asof（防未来函数）"
    assert "600000" in out


def test_valuation_load_falls_back_when_store_has_no_window():
    """数据层未落地 start/end（TypeError）时，兜底 SQL 也必须带两侧窗口。"""
    from aiq.pipeline.stages.features import _load_valuation_window
    store = _FakeValStore(supports_window=False)
    ctx = type("C", (), {"store": store, "universe": ["600000", "600001"]})()
    out = _load_valuation_window(ctx, _ASOF)
    assert store.queries, "兜底路径未走 store.query"
    sql, params = store.queries[0]
    assert "trade_date>=?" in sql and "trade_date<=?" in sql, \
        f"兜底 SQL 缺窗口：{sql}"
    assert params[-2] < params[-1]
    assert params[-1] == "2026-09-30"
    assert set(out) == {"600000", "600001"}


def test_ind_state_all_windows_bounded_by_asof():
    """_build_ind_state 的四条查询窗口上界都必须是 asof；pb 窗口跟配置年数走。"""
    from aiq.pipeline.stages.features import _build_ind_state
    store = _FakeValStore()
    ctx = type("C", (), {"store": store, "cfg": {"ml": {"valuation_window_years": 5}}})()
    out = _build_ind_state(ctx, _ASOF)
    assert out is not None
    hi = "2026-09-30"
    pb_sql = [q for q in store.queries if "pb_mrq" in q[0]]
    assert pb_sql, "未查询 pb_mrq"
    _sql, params = pb_sql[0]
    assert "trade_date >= ?" in _sql and "trade_date <= ?" in _sql, \
        f"pb 查询缺窗口（会全表进内存）：{_sql}"
    # params 形如 (pb_lo, hi, dv)：用位置断言而不是 params[-1]，
    # 因为 2026-10-23 起 data_version 被追加为最后一个参数。
    assert params[1] == hi, "pb 窗口上界必须是 asof"
    assert params[0] == (pd.Timestamp(hi) - pd.Timedelta(days=365 * 5)) \
        .strftime("%Y-%m-%d"), "pb 窗口下界未跟 ml.valuation_window_years"
    # 其余三条（daily_bar / fund_flow_daily / commodity_daily）上界同样 = asof。
    # ⚠️ 不能断言 `params[-1] == hi`：2026-10-23 起 daily_bar/daily_valuation 的
    # 查询会把 data_version 追加为最后一个参数（见下一个断言），所以上界改用
    # "hi 出现在参数里"来判定。
    for _q, _p in store.queries:
        if "trade_date <=" in _q:
            assert hi in _p, f"窗口上界不是 asof：{_q} params={_p}"
    # P0 回归锁（2026-10-23 实盘事故）：带 data_version 的表必须显式过滤，
    # 否则 v1 与 v2（前复权影子版本）同 (symbol, trade_date) 两行会让
    # build_industry_momentum/state 的 pivot 抛 "duplicate entries" →
    # 8 个 f_ind_* 特征在实盘全 NaN（占模型 gain 7.05%）且**不报错**。
    for _q, _p in store.queries:
        if "FROM daily_bar" in _q or "FROM daily_valuation" in _q:
            assert "data_version" in _q, \
                f"该表主键含 data_version，查询必须过滤（否则特征静默全 NaN）：{_q}"


def test_val_window_years_default_is_3():
    """缺省 valuation_window_years=3；非法值回退 3（不许变成无窗口/0）。"""
    from aiq.pipeline.stages.features import _valuation_window_years
    assert _valuation_window_years({}) == 3
    assert _valuation_window_years({"ml": {}}) == 3
    assert _valuation_window_years({"ml": {"valuation_window_years": 0}}) == 3
    assert _valuation_window_years({"ml": {"valuation_window_years": "bad"}}) == 3
    assert _valuation_window_years({"ml": {"valuation_window_years": 5}}) == 5


def test_valuation_fallback_against_real_store(store):
    """真库校验兜底 SQL：窗口外的行、asof 之后的行都不得进来。

    现状 sqlite_store.load_valuation_many 无 start/end → 走 _load_valuation_window
    的 TypeError 兜底分支（数据层落地新签名后本测试自动转测新签名，语义不变）。
    """
    from aiq.pipeline.stages.features import _load_valuation_window

    store.upsert_valuation([
        {"symbol": "600000", "trade_date": "2026-06-01", "pb_mrq": 1.0},   # 窗口外
        {"symbol": "600000", "trade_date": "2026-09-29", "pb_mrq": 1.2},
        {"symbol": "600000", "trade_date": "2026-09-30", "pb_mrq": 1.3},
        {"symbol": "600000", "trade_date": "2026-10-08", "pb_mrq": 1.4},   # asof 之后
    ], "v1")
    ctx = type("C", (), {"store": store, "universe": ["600000"]})()
    out = _load_valuation_window(ctx, _ASOF)
    dates = sorted(r["trade_date"] for r in out["600000"])
    assert dates == ["2026-09-29", "2026-09-30"], f"窗口过滤失效：{dates}"
    # 转 DataFrame 后列名必须是真实列名（pandas 3.0.5 对 sqlite3.Row 会给整数列）
    df = pd.DataFrame(out["600000"])
    assert "trade_date" in df.columns and "pb_mrq" in df.columns
