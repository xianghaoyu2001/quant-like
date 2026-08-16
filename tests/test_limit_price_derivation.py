"""P0 回归（2026-08-16）：涨跌停参考价推导与污染清洗。

三处根因修复的行为锁定：
1. 增量窗口首根的昨收从库内 prev_close 取——不再产出 NaN 覆盖库内正确值
   （配合 sqlite_store.upsert_bars 的 COALESCE 双保险）。
2. 推导参考价必须 bracket 当日 [low, high]（区间自校验）——复权失真/
   新股无涨跌幅限制期置 NaN（未知），不下发可证伪的错误参考价。
3. _drop_polluted 阈值 1000%：复牌真实暴涨（+488%）保留，指数覆盖级
   污染（+30000%）剔除。
4. price_limit_ratio ST 档：主板 ST 5%，创业板/科创板（含 ST）20%。
"""

from __future__ import annotations

import pandas as pd

from aiq.common.constants import price_limit_ratio
from aiq.data.incremental import _drop_polluted, _normalize_bars

DATA_VERSION = "v1"


def _bars(sym: str, closes: list[float], highs: list[float] | None = None,
          lows: list[float] | None = None) -> pd.DataFrame:
    n = len(closes)
    return pd.DataFrame({
        "symbol": sym,
        "trade_date": pd.bdate_range("2026-01-01", periods=n).strftime("%Y-%m-%d"),
        "open": [c * 0.999 for c in closes],
        "high": highs or [c * 1.005 for c in closes],
        "low": lows or [c * 0.995 for c in closes],
        "close": closes,
        "volume": [1e6] * n,
        "amount": None,
    })


def test_first_row_limit_from_db_prev():
    """窗口首根昨收由 prev_close 提供——涨跌停价非 NaN。"""
    df = _bars("600519", [100.0, 101.0, 102.0])
    out = _normalize_bars(df, prev_close={"600519": 99.0})
    assert abs(out.iloc[0]["limit_up"] - round(99.0 * 1.1, 2)) < 1e-9
    assert abs(out.iloc[0]["limit_down"] - round(99.0 * 0.9, 2)) < 1e-9
    assert abs(out.iloc[1]["limit_up"] - round(100.0 * 1.1, 2)) < 1e-9


def test_first_row_limit_nan_without_prev():
    df = _bars("600519", [100.0, 101.0])
    out = _normalize_bars(df)
    assert pd.isna(out.iloc[0]["limit_up"])
    assert pd.notna(out.iloc[1]["limit_up"])


def test_bracket_check_invalidates_false_reference():
    """当日 high 超过推导涨停参考（如新股无限制期 +30%）→ 参考价置 NaN。"""
    # 主板 600519：昨收 100 → 推导涨停 110；当日 high 130 > 110 → 参考失效
    df = _bars("600519", [100.0, 130.0, 128.0],
               highs=[100.5, 130.0, 129.0], lows=[99.5, 125.0, 126.0])
    out = _normalize_bars(df)
    assert pd.isna(out.iloc[1]["limit_up"])
    assert pd.isna(out.iloc[1]["limit_down"])
    # 正常日不受影响
    assert pd.notna(out.iloc[2]["limit_up"])


def test_st_ratio_tiers():
    assert price_limit_ratio("600519") == 0.10
    assert price_limit_ratio("600519", is_st=True) == 0.05
    assert price_limit_ratio("688981") == 0.20
    assert price_limit_ratio("688981", is_st=True) == 0.20   # 科创板 ST 仍 20%
    assert price_limit_ratio("300750") == 0.20
    df = _bars("600001", [100.0, 101.0])
    out = _normalize_bars(df, st_symbols={"600001"})
    assert abs(out.iloc[1]["limit_up"] - round(100.0 * 1.05, 2)) < 1e-9


def test_drop_polluted_keeps_resumption_drops_garbage():
    closes = [10.0, 10.2, 58.8, 60.0, 3000.0]   # +477% 复牌保留；+4900% 污染剔除
    df = _bars("000001", closes)
    out = _drop_polluted(df)
    assert list(out["close"]) == [10.0, 10.2, 58.8, 60.0]


def test_drop_polluted_nonpositive_price():
    df = _bars("000001", [10.0, 0.0, 10.1])
    out = _drop_polluted(df)
    assert list(out["close"]) == [10.0, 10.1]


def test_upsert_null_does_not_overwrite_valid_limits(store):
    """COALESCE 保护：NULL（未知）不得覆盖库内已有参考价。"""
    rows = _bars("600519", [100.0, 101.0]).to_dict("records")
    for r in rows:
        r["limit_up"] = None
        r["limit_down"] = None
        r["suspended"] = 0
    # 第一遍：带参考价写入
    good = _normalize_bars(_bars("600519", [100.0, 101.0]))
    store.upsert_bars(good.to_dict("records"), DATA_VERSION, source="eastmoney")
    # 第二遍：同 source、参考价全 None（旧 bug 的 NaN 覆盖场景）
    store.upsert_bars(rows, DATA_VERSION, source="eastmoney")
    out = store.load_bars("600519", DATA_VERSION)
    assert out[1]["limit_up"] is not None
    assert abs(out[1]["limit_up"] - round(100.0 * 1.1, 2)) < 1e-9


def test_normalize_drops_garbage_before_deriving_limits():
    """污染行不作为次日 prev（先清洗再推导）。"""
    closes = [10.0, 3000.0, 10.5]   # 中间行污染
    df = _bars("600519", closes)
    out = _normalize_bars(df)
    # 污染行剔除后，10.5 的 prev 是 10.0（不是 3000）
    assert list(out["close"]) == [10.0, 10.5]
    assert abs(out.iloc[1]["limit_up"] - round(10.0 * 1.1, 2)) < 1e-9
