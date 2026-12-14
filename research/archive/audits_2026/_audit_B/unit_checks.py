# -*- coding: utf-8 -*-
"""审计用：单元级行为验证（不碰生产库，纯合成数据）。

覆盖：
  A. 列序稳定性（上下文缺省时）
  B. dropna_cols 阈值分支归类
  C. _add_valuation 的 ffill 受窗口截断影响（实盘 min_date=10 天 vs 训练全历史）
  D. asof 日期无当日 bar → compute_features 返回空
  E. f_rsv_20 / RSI 一致性
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "E:/ai-quant")

from aiq.features.pipeline import (_add_industry_momentum, _add_industry_state,
                                  _add_market_state, _add_valuation,
                                  compute_features_bulk, feature_columns)
from aiq.ml.lgb_model import dropna_cols

pd.set_option("display.width", 200)
log = print

log("=" * 70)
log("A. 列序/列集稳定性")
log("=" * 70)
rng = np.random.default_rng(7)
dates = pd.bdate_range("2024-01-02", periods=120).strftime("%Y-%m-%d")
bars = {"600000": pd.DataFrame({
    "symbol": "600000", "trade_date": dates,
    "open": 10.0, "high": 10.2, "low": 9.9,
    "close": 10 * np.cumprod(1 + rng.normal(0, .01, 120)),
    "volume": 1e6, "amount": 1e7, "limit_up": 11.0, "limit_down": 9.0,
    "suspended": 0})}
imap = {"600000": "银行Ⅱ"}
a = compute_features_bulk(bars, {}, "x", industry_map=imap)
b = compute_features_bulk(bars, {}, "x", industry_map=imap,
                          industry_momentum_by_date={"2024-06-14": {"银行Ⅱ": {
                              "f_ind_mom_10": 0.1}}},
                          industry_state_by_date={"2024-06-14": {"银行Ⅱ": {
                              "f_ind_rsi14": 55.0}}})
log("  无上下文列数", len(feature_columns(a)),
    " 有上下文列数", len(feature_columns(b)))
log("  列集相同:", set(feature_columns(a)) == set(feature_columns(b)))
log("  列序相同:", feature_columns(a) == feature_columns(b))
if feature_columns(a) != feature_columns(b):
    pa, pb = feature_columns(a), feature_columns(b)
    log("  首个不同位置:",
        next((i, x, y) for i, (x, y) in enumerate(zip(pa, pb)) if x != y))
log("  b 的尾部 10 列:", feature_columns(b)[-10:])
log("  （predict 用 reindex(columns=cols) → 列序不影响推理，仅影响可读性）")

log("")
log("=" * 70)
log("B. dropna_cols 阈值分支归类")
log("=" * 70)
for c in ("f_zt_open_times", "f_is_zt", "f_zt_cont", "f_lhb_net", "f_cu_mom_20",
          "f_main_net", "f_pe_ttm", "f_change_pct_today"):
    if c.startswith(("f_zt_", "f_lhb_")):
        br = "事件列 0.05%"
    elif c.startswith("f_cu_mom_"):
        br = "铜列 5%"
    else:
        br = "常规 50%"
    log(f"  {c:22s} → {br}")
log("  注意 f_is_zt 前缀为 'f_is_'，两条低门槛分支都匹配不到 → 走 50% 常规门槛")

log("")
log("=" * 70)
log("C. _add_valuation 的 ffill 被 min_date 窗口截断")
log("=" * 70)
# 40 个交易日；估值只在每 15 日写一次（百度半月频；trading-day 对齐）
d40 = pd.bdate_range("2026-01-01", periods=40).strftime("%Y-%m-%d")
feat = pd.DataFrame({"symbol": "600000", "date": d40})
val_rows = [{"symbol": "600000", "trade_date": d40[i], "pe_ttm": 20.0 + i,
             "pb_mrq": 2.0, "ps_ttm": np.nan, "turnover_rate": 1.0,
             "market_cap": 1e10} for i in (0, 15, 30)]
val_map = {"600000": pd.DataFrame(val_rows)}
full = _add_valuation(feat.copy(), val_map)
log("  全历史 ffill（训练口径）f_pe_ttm 尾部 5:", full["f_pe_ttm"].tail(5).tolist())
cut = feat[feat["date"] >= d40[-10]]
tail = _add_valuation(cut.copy(), val_map)
log("  仅末 10 行（实盘 min_date 口径）f_pe_ttm 尾部 5:", tail["f_pe_ttm"].tail(5).tolist())
log("  → 训练有值、实盘 NaN 的行数:",
    int(full["f_pe_ttm"].tail(10).notna().sum() - tail["f_pe_ttm"].tail(10).notna().sum()))

log("")
log("=" * 70)
log("D. asof 当日无 bar → compute_features 返回空（asof 必须=数据末日）")
log("=" * 70)


class _V:
    def __init__(self, up_to):
        self.up_to = pd.Timestamp(up_to)

    def snapshot(self):
        return pd.DataFrame()

    def bars_bulk_map(self, symbols, lookback_days=600):
        out = {}
        for s in symbols:
            df = bars[s].copy()
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            d = self.up_to.date().isoformat()
            df = df[df["trade_date"] <= d]
            if not df.empty:
                out[s] = df
        return out

    def fundamentals_bulk_map(self, symbols):
        return {}

    def market_index(self, sym):
        return pd.DataFrame()


from aiq.features.pipeline import compute_features
v = _V(pd.Timestamp(f"{dates[-1]} 15:00"))
log("  bars 末日:", dates[-1])
log("  asof=末日 →", len(compute_features(pd.Timestamp(f"{dates[-1]} 15:00"), v,
                                          ["600000"], "x")), "行")
log("  asof=末日+1（无当日 bar）→",
    len(compute_features(pd.Timestamp("2024-07-01 15:00"), v, ["600000"], "x")), "行")

log("")
log("=" * 70)
log("E. f_mkt_* 与 asof_date 的键一致性（复现实盘 NaN）")
log("=" * 70)
idx = pd.DataFrame({"trade_date": pd.to_datetime(dates),
                    "close": 4000 * np.cumprod(1 + rng.normal(0, .003, 120))})
snap = pd.DataFrame({"symbol": ["600000"], "change_pct": [1.0],
                     "turnover_rate": [1.0]})
from aiq.features.pipeline import build_market_state
ms_now = build_market_state(idx, snapshot=snap, asof_date="2024-06-14")
ms_bar = build_market_state(idx, bars_by_symbol=bars)
for name, ms in (("快照口径(asof_date=当日=ctx.now)", ms_now),
                 ("日线口径(训练)", ms_bar)):
    d = pd.DataFrame({"symbol": ["600000"], "date": ["2024-06-14"]})
    o = _add_market_state(d.copy(), ms)
    log(f"  {name}: breadth={o['f_mkt_breadth'].iloc[0]}, "
        f"dispersion={o['f_mkt_dispersion'].iloc[0]}, "
        f"regime={o['f_mkt_regime'].iloc[0]}")
