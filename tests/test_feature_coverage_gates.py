# -*- coding: utf-8 -*-
"""特征覆盖率门槛（P0，2026-10-23 审计 B 修复的回归锁）。

锁定三件事（每条都对应一个"注释写着已修、实际从未生效"的死特征）：

① `f_is_zt` 必须以**事件列**身份走 0.05% 低门槛。
   旧实现 `dropna_cols` 只匹配前缀 `("f_zt_", "f_lhb_")`，而 `f_is_zt` 是
   `f_is_` 开头 → 落到 50% 常规门槛 → 覆盖率 0.06% 的事件列永世不入模，
   连 `fillers` 的 0.0 也拿不到（会被填成"涨停"对应的缩放值，语义反了）。

② `f_cu_mom_*` 的门槛必须是 0.5% 而不是 5%。
   这两列"设计上只覆盖有色系行业"，生产实测 train_df 行覆盖
   主板 2.87% / 科创 0.29%——5% 门槛与设计自相矛盾，该族自 2026-08-24 上线
   起从未进入任何模型。

③ `f_ps_ttm` 在源数据全 NULL 时整列不生成。
   生产 `daily_valuation.ps_ttm` 6,560,728 行里非空 = 0；旧实现无条件生成，
   每帧白背一列全 NaN。注意：审计确认它**从未入模**（44 个 artifact 均无此列），
   所以这是卫生问题，不是"混进了模型"。

另含：分档互不串味、`f_is_688`/`f_is_300` 不得被误判成事件列、铜行业映射
按 industry_map 实际取值生效。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from aiq.features.pipeline import (_add_industry_state, build_industry_state,
                                   is_cu_industry)
from aiq.ml.lgb_model import (coverage_gate, dropna_cols, is_design_sparse_col,
                             is_event_col)


def _frame(n: int, **cols) -> pd.DataFrame:
    """构造 n 行的特征帧（含 symbol/date，其余列由 cols 给定非空行数）。"""
    df = pd.DataFrame({
        "symbol": ["600000"] * n,
        "date": pd.bdate_range("2024-01-02", periods=n).strftime("%Y-%m-%d"),
        "f_always": np.arange(n, dtype="float32"),
    })
    for name, k in cols.items():
        v = np.full(n, np.nan, dtype="float32")
        v[:k] = 1.0
        df[name] = v
    return df


# ---------------------------------------------------------------------------
# ① f_is_zt 走事件列低门槛
# ---------------------------------------------------------------------------
def test_is_zt_uses_event_gate_not_default():
    """0.1% 覆盖的 f_is_zt 必须保留；同覆盖的普通列必须剔除。"""
    n = 20_000
    k = 20                                   # 20/20000 = 0.1%
    df = _frame(n, f_is_zt=k, f_dummy_sparse=k)
    kept = dropna_cols(df)
    assert "f_is_zt" in kept, "f_is_zt 未走事件列低门槛（仍被 50% 门槛剔除）"
    assert "f_dummy_sparse" not in kept, "普通列不应享受事件列门槛"
    assert coverage_gate("f_is_zt") == 0.0005


def test_event_col_membership():
    for c in ("f_is_zt", "f_zt_cont", "f_zt_open_times", "f_lhb_net", "f_lhb_buy"):
        assert is_event_col(c), f"{c} 应属事件列（缺失=无事件，fill 0）"
    # 板块指示列 100% 覆盖，绝不能当事件列（否则 fill 语义变成"无事件"）
    for c in ("f_is_688", "f_is_300"):
        assert not is_event_col(c), f"{c} 不是事件列"
        assert not is_design_sparse_col(c)
        assert coverage_gate(c) == 0.5


# ---------------------------------------------------------------------------
# ② f_cu_mom_* 门槛 0.5%
# ---------------------------------------------------------------------------
def test_cu_mom_gate_accepts_designed_sparse_coverage():
    """科创轨实测量级（0.29%）必须通过；旧 5% 门槛下必然被剔除。"""
    n = 10_000
    df = _frame(n, f_cu_mom_20=29, f_cu_mom_60=29)      # 0.29%
    kept = dropna_cols(df)
    assert {"f_cu_mom_20", "f_cu_mom_60"} <= set(kept)
    assert coverage_gate("f_cu_mom_20") == 0.001
    # 旧规则（5% 硬门槛）下的判定——证明这次改动确实改变了结局
    assert 29 / n < 0.05


def test_cu_mom_gate_still_has_teeth():
    """门槛降低不等于无条件放行：0.05% 的 f_cu_mom_* 仍应被剔除。"""
    df = _frame(10_000, f_cu_mom_20=5)                  # 0.05% < 0.5%
    assert "f_cu_mom_20" not in dropna_cols(df)


def test_gate_tiers_do_not_leak():
    """三档阈值互不串味。"""
    assert coverage_gate("f_lhb_net") == 0.0005
    assert coverage_gate("f_cu_mom_20") == 0.001
    assert coverage_gate("f_pe_ttm") == 0.5
    assert coverage_gate("f_is_688") == 0.5


# ---------------------------------------------------------------------------
# ③ f_ps_ttm：源全 NULL 不生成
# ---------------------------------------------------------------------------
def _val_frame(symbols, dates, ps=None, n=None):
    """构造 {symbol: valuation DataFrame}；ps=None 表示 ps_ttm 全空。"""
    out = {}
    for s in symbols:
        rows = {
            "symbol": [s] * len(dates),
            "trade_date": list(dates),
            "pe_ttm": [20.0] * len(dates),
            "pb_mrq": [2.0] * len(dates),
            "ps_ttm": list(ps) if ps is not None else [None] * len(dates),
            "turnover_rate": [1.5] * len(dates),
            "market_cap": [1e10] * len(dates),
        }
        out[s] = pd.DataFrame(rows)
    return out


def test_ps_ttm_not_generated_when_source_all_null():
    """生产实况：ps_ttm 全 NULL → 整列不生成；其余 4 列照旧（列集契约不动）。"""
    from aiq.features.pipeline import _add_valuation

    dates = pd.bdate_range("2024-01-02", periods=5).strftime("%Y-%m-%d")
    df = pd.DataFrame({"symbol": ["600000"] * 5, "date": list(dates)})
    out = _add_valuation(df.copy(), _val_frame(["600000"], dates))
    assert "f_ps_ttm" not in out.columns, "源无值却仍生成了 f_ps_ttm"
    for c in ("f_pe_ttm", "f_pb_mrq", "f_turnover", "f_market_cap_log"):
        assert c in out.columns, f"在模估值列 {c} 不得因本次改动消失"
    assert out["f_pe_ttm"].notna().all()


def test_ps_ttm_generated_when_source_has_values():
    """源侧一旦回补 ps_ttm，该列自动恢复（单调，无需改配置）。"""
    from aiq.features.pipeline import _add_valuation

    dates = pd.bdate_range("2024-01-02", periods=5).strftime("%Y-%m-%d")
    df = pd.DataFrame({"symbol": ["600000"] * 5, "date": list(dates)})
    out = _add_valuation(df.copy(), _val_frame(["600000"], dates, ps=[5.0] * 5))
    assert "f_ps_ttm" in out.columns
    assert out["f_ps_ttm"].notna().all()


def test_all_null_column_dropped_even_if_generated():
    """兜底：任何全 NaN 的 f_* 列都进不了模型（覆盖率 0 < 最小门槛）。"""
    df = _frame(1_000, f_all_null=0)
    assert "f_all_null" not in dropna_cols(df)


def test_valuation_missing_columns_do_not_raise():
    """源表缺列（如 ps_ttm 整列缺失）时不得 KeyError。"""
    from aiq.features.pipeline import _add_valuation

    dates = pd.bdate_range("2024-01-02", periods=3).strftime("%Y-%m-%d")
    v = pd.DataFrame({"symbol": ["600000"] * 3, "trade_date": list(dates),
                      "pe_ttm": [10.0] * 3})
    df = pd.DataFrame({"symbol": ["600000"] * 3, "date": list(dates)})
    out = _add_valuation(df.copy(), {"600000": v})
    assert out["f_pe_ttm"].notna().all()
    assert "f_ps_ttm" not in out.columns


# ---------------------------------------------------------------------------
# 铜行业映射：关键词规则 + 以 industry_map 实际取值为准
# ---------------------------------------------------------------------------
def test_cu_industry_rule_matches_real_sw_names():
    for name in ("有色金属", "工业金属", "能源金属", "铝", "锂", "钼",
                 "金属新材料"):
        assert is_cu_industry(name), f"{name} 应属铜广播范围"
    for name in ("黄金", "白银", "贵金属", "普钢", "钢铁", "板材", "电子",
                 "银行Ⅱ", "机械设备", "耐火材料", "", None):
        assert not is_cu_industry(name), f"{name} 不应属铜广播范围"


def _bars(sym: str, closes, dates) -> pd.DataFrame:
    p = np.asarray(closes, dtype=float)
    return pd.DataFrame({
        "symbol": sym, "trade_date": dates, "open": p, "high": p, "low": p,
        "close": p, "volume": np.full(len(p), 1e6), "amount": None,
        "limit_up": p * 1.1, "limit_down": p * 0.9, "suspended": 0})


def test_build_industry_state_broadcasts_cu_momentum_by_keyword():
    """有色金属/铝 拿到 f_cu_mom_*；银行Ⅱ 不拿（NaN）。"""
    dates = pd.bdate_range("2026-06-01", periods=70).strftime("%Y-%m-%d")
    bars = {
        "600111": _bars("600111", [100.0] * 70, dates),   # 有色金属
        "600219": _bars("600219", [50.0] * 70, dates),     # 铝
        "600036": _bars("600036", [40.0] * 70, dates),     # 银行Ⅱ
    }
    imap = {"600111": "有色金属", "600219": "铝", "600036": "银行Ⅱ"}
    cu = pd.DataFrame({"symbol": "CU", "trade_date": dates,
                       "close": [70000.0 + 100.0 * i for i in range(70)]})
    st = build_industry_state(bars, imap, commodity_df=cu)
    last = dates[-1]
    assert "f_cu_mom_20" in st[last]["有色金属"]
    assert "f_cu_mom_20" in st[last]["铝"]
    assert "f_cu_mom_20" not in st[last].get("银行Ⅱ", {})

    df = pd.DataFrame({
        "symbol": ["600111", "600219", "600036"],
        "date": [last, last, last],
        "f_ret_5": [0.01, 0.02, 0.03]})
    out = _add_industry_state(df.copy(), imap, st)
    assert out.loc[0, "f_cu_mom_20"] == st[last]["有色金属"]["f_cu_mom_20"]
    assert out.loc[1, "f_cu_mom_20"] == st[last]["铝"]["f_cu_mom_20"]
    assert pd.isna(out.loc[2, "f_cu_mom_20"])


def test_cu_momentum_is_asof_shifted():
    """f_cu_mom_* 必须 shift(1)——T 日值只能用 ≤T-1 的铜收盘。"""
    dates = pd.bdate_range("2026-06-01", periods=40).strftime("%Y-%m-%d")
    closes = [70000.0 + 100.0 * i for i in range(40)]
    cu = pd.DataFrame({"symbol": "CU", "trade_date": dates, "close": closes})
    bars = {"600111": _bars("600111", [100.0] * 40, dates)}
    st = build_industry_state(bars, {"600111": "有色金属"}, commodity_df=cu)
    for i, d in enumerate(dates):
        got = st.get(d, {}).get("有色金属", {}).get("f_cu_mom_20")
        # 期望：用 T-1 与 T-21 的收盘（即 shift(1) 后的 20 日动量）
        exp = None
        if i - 1 >= 20:
            exp = closes[i - 1] / closes[i - 1 - 20] - 1.0
        if exp is None:
            assert got is None, f"{d} 窗口不足却产生了值 {got}"
        else:
            assert abs(got - exp) < 1e-12, f"{d} f_cu_mom_20={got} 非 shift(1) 口径"
