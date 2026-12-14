# -*- coding: utf-8 -*-
"""修复前后实测对比：真实生产数据 + 真实上下文，旧/新门槛同时评估。

方法（只读生产库，不改工作树）：
  · "修复前"口径通过运行时还原实现：
      - 铜行业映射：monkeypatch `pipeline.is_cu_industry` 回旧的 6 个硬编码名
      - f_ps_ttm：在修复后的帧上补一列全 NaN（旧实现无条件生成）
  · 旧/新门槛各自独立实现（旧规则内联复刻，新规则取 aiq.ml.lgb_model）
  · 分母：特征帧行数；分子：该列非空行数 —— 与 dropna_cols 完全同口径
"""
from __future__ import annotations

import sqlite3
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "E:/ai-quant")
DB = "E:/aiq-portable/data/aiq.db"
DV = "v1"
START = "2024-06-01"        # 约 2.5 年，覆盖 train 段主体
N_SYMBOLS = 200
log = print


def q(sql, params=()):
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        return pd.DataFrame([dict(r) for r in con.execute(sql, params).fetchall()])
    finally:
        con.close()


from aiq.features import pipeline as P
from aiq.ml.lgb_model import coverage_gate, dropna_cols, is_event_col

# ---------------- 载入真实数据 ----------------
bars = q("""SELECT symbol, trade_date, open, high, low, close, volume, amount,
                   limit_up, limit_down, suspended
            FROM daily_bar WHERE data_version=? AND trade_date>=?""", (DV, START))
for c in ("open", "high", "low", "close", "volume", "amount", "limit_up", "limit_down"):
    bars[c] = pd.to_numeric(bars[c], errors="coerce")
bars["trade_date"] = pd.to_datetime(bars["trade_date"])
log(f"日线 {len(bars)} 行 / {bars.symbol.nunique()} 只")

rng = np.random.default_rng(20261023)
all_syms = sorted(bars.symbol.unique())
sample = sorted(rng.choice(all_syms, min(N_SYMBOLS, len(all_syms)), replace=False))
bars = bars[bars.symbol.isin(sample)]
bars_map = {s: g.sort_values("trade_date").reset_index(drop=True)
            for s, g in bars.groupby("symbol")}
log(f"抽样 {len(bars_map)} 只 / {len(bars)} 行")

ind = q("SELECT symbol, industry FROM instrument WHERE industry IS NOT NULL "
        "AND industry!=''")
imap = dict(zip(ind.symbol, ind.industry))
log(f"行业映射 {len(imap)} 条 / {len(set(imap.values()))} 个行业")

ff = q("SELECT trade_date, symbol, main_net, amount FROM fund_flow_daily "
       "WHERE trade_date>=?", (START,))
val = q("""SELECT symbol, trade_date, pe_ttm, pb_mrq, ps_ttm, turnover_rate,
                  market_cap FROM daily_valuation WHERE trade_date>=?""", (START,))
for c in ("pe_ttm", "pb_mrq", "ps_ttm", "turnover_rate", "market_cap"):
    val[c] = pd.to_numeric(val[c], errors="coerce")
val_map = {s: g for s, g in val.groupby("symbol")}
cu = q("SELECT trade_date, symbol, close FROM commodity_daily")
log(f"资金流 {len(ff)} 行 / 估值 {len(val)} 行（ps_ttm 非空 {int(val.ps_ttm.notna().sum())}）"
    f" / 商品 {len(cu)} 行")

# 情绪（含涨停池，用于 f_is_zt 等列是否出现在帧里）
from aiq.features.pipeline import (build_industry_state, compute_features_bulk,
                                   load_sentiment_by_date)


class _S:
    def query(self, sql, params=()):
        return q(sql, params).to_dict("records")


sent = load_sentiment_by_date(_S(), start=START)
log(f"情绪日期 {len(sent)} 个；含涨停行的日期 "
    f"{sum(1 for v in sent.values() if any('f_is_zt' in f for f in v.values()))} 个")

# ---------------- 构建：新口径 ----------------
state_new = build_industry_state(bars_map, imap, ff, val, cu)
df_new = compute_features_bulk(bars_map, {}, "audit", industry_map=imap,
                              valuation_by_symbol=val_map, sentiment_by_date=sent,
                              industry_state_by_date=state_new)

# ---------------- 构建：旧口径（运行时还原） ----------------
_OLD_CU = ("有色金属", "工业金属", "能源金属", "小金属", "有色冶炼", "金属新材料")
_orig = P.is_cu_industry
P.is_cu_industry = lambda n: bool(n) and n in _OLD_CU     # 旧：硬编码 6 名
try:
    state_old = build_industry_state(bars_map, imap, ff, val, cu)
    df_old = compute_features_bulk(bars_map, {}, "audit", industry_map=imap,
                                   valuation_by_symbol=val_map,
                                   sentiment_by_date=sent,
                                   industry_state_by_date=state_old)
finally:
    P.is_cu_industry = _orig
# 旧实现无条件生成 f_ps_ttm（全 NaN）
df_old["f_ps_ttm"] = np.nan

FAMILIES = {
    "f_is_zt": ("f_is_zt",),
    "f_zt_cont / f_zt_open_times": ("f_zt_cont", "f_zt_open_times"),
    "f_cu_mom_20 / f_cu_mom_60": ("f_cu_mom_20", "f_cu_mom_60"),
    "f_ps_ttm": ("f_ps_ttm",),
    "f_main_net*": ("f_main_net", "f_main_net_ratio", "f_super_large_net", "f_large_net"),
    "f_lhb_net / f_lhb_buy": ("f_lhb_net", "f_lhb_buy"),
}


def old_gate(c: str) -> float:
    if c.startswith(("f_zt_", "f_lhb_")):
        return 0.0005
    if c.startswith("f_cu_mom_"):
        return 0.05
    return 0.5


def fcols(df):
    return [c for c in df.columns if c.startswith("f_") and c != "f_date"]


log("")
log("=" * 96)
log(f"{'列':30s} {'修复前覆盖':>10s} {'修复后覆盖':>10s} {'旧门槛':>8s} {'新门槛':>8s} "
    f"{'旧':>4s} {'新':>4s}")
log("=" * 96)
rows = []
for fam, cols in FAMILIES.items():
    for c in cols:
        cov_old = float(df_old[c].notna().mean()) if c in df_old.columns else float("nan")
        cov_new = float(df_new[c].notna().mean()) if c in df_new.columns else float("nan")
        g_old, g_new = old_gate(c), coverage_gate(c)
        keep_old = (c in df_old.columns) and cov_old >= g_old
        keep_new = (c in df_new.columns) and cov_new >= g_new
        log(f"{c:30s} {cov_old:10.5f} {cov_new:10.5f} {g_old:8.4f} {g_new:8.4f} "
            f"{'Y' if keep_old else '-':>4s} {'Y' if keep_new else '-':>4s}")
        rows.append(dict(col=c, fam=fam, cov_old=cov_old, cov_new=cov_new,
                         gate_old=g_old, gate_new=g_new,
                         keep_old=keep_old, keep_new=keep_new))

log("")
log(f"f_* 列数：修复前 {len(fcols(df_old))}  修复后 {len(fcols(df_new))} "
    f"（差 {len(fcols(df_new))-len(fcols(df_old))}）")
_keep_old = [c for c in fcols(df_old) if c in df_old.columns
             and df_old[c].notna().mean() >= old_gate(c)]
_keep_new = dropna_cols(df_new)
log(f"经旧门槛保留：{len(_keep_old)} 列（旧列集 {len(fcols(df_old))}）")
log(f"经新门槛保留：{len(_keep_new)} 列（新列集 {len(fcols(df_new))}）")
log(f"旧列集被旧门槛剔除：{sorted(set(fcols(df_old)) - set(_keep_old))}")
log(f"新列集被新门槛剔除：{sorted(set(fcols(df_new)) - set(_keep_new))}")
df_old.drop(columns=[c for c in ("_d", "_s") if c in df_old.columns]).to_pickle(
    "E:/ai-quant/research/_audit_B/df_old.pkl")
df_new.drop(columns=[c for c in ("_d", "_s") if c in df_new.columns]).to_pickle(
    "E:/ai-quant/research/_audit_B/df_new.pkl")

newly_in = [r["col"] for r in rows if r["keep_new"] and not r["keep_old"]]
newly_out = [r["col"] for r in rows if r["keep_old"] and not r["keep_new"]]
log("")
log("★ 下次重训【新增】的列:", newly_in if newly_in else "（无）")
log("★ 下次重训【消失】的列:", newly_out if newly_out else "（无）")
log("★ 仍在门槛外的列:",
    [r["col"] for r in rows if not r["keep_new"]])

# 相关性检查：确认 f_cu_mom 不是常数/单值哑变量
for c in ("f_cu_mom_20", "f_cu_mom_60"):
    if c in df_new.columns:
        s = df_new[c].dropna()
        log(f"  {c}: 非空 {len(s)} 行, 唯一值 {s.nunique()}, "
            f"覆盖行业 {df_new.loc[df_new[c].notna(), 'symbol'].map(imap).nunique()} 个, "
            f"覆盖股票 {df_new.loc[df_new[c].notna(), 'symbol'].nunique()} 只")
