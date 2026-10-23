# -*- coding: utf-8 -*-
"""修复前实测（精确版）：按 train.py 的真实切分口径算 dropna_cols 覆盖率。

重建口径（与 aiq/pipeline/train.py / aiq/ml/lgb_model.py 对齐）：
  dates(all)      = 训练窗口内的交易日
  labeled_dates   = dates[:-h-1]              # make_labels 尾部 h+1 天无标签
  cut             = int(len(labeled_dates)*0.8)
  train_dates     = labeled_dates[:max(cut-h,1)]   # 前 80% 减去 purge
  denom(symbol)   = max(0, #bars(symbol, train_dates) - 60)   # technical 的 iloc[60:]
  numer           = 落在 (symbol, train_dates) 且该列非空的行数
  ST 剔除 + 只算 >=train_min_bars 根的 symbol + 分轨 boards
"""
from __future__ import annotations

import sqlite3
import sys

import numpy as np
import pandas as pd

DB = "E:/aiq-portable/data/aiq.db"
DV = "v1"
YEARS, H, MIN_BARS = 5, 20, 1200
STAR = ("688", "689")
MAIN = ("600", "601", "603", "605", "000", "001", "002", "003", "300", "301", "302")

con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
con.row_factory = sqlite3.Row


def q(sql, params=()):
    return pd.DataFrame([dict(r) for r in con.execute(sql, params).fetchall()])


log = print

end = q("SELECT MAX(trade_date) d FROM daily_bar")["d"].iloc[0]
start = (pd.Timestamp(end) - pd.Timedelta(days=365 * YEARS + 30)).strftime("%Y-%m-%d")
bars = q("""SELECT symbol, trade_date FROM daily_bar
            WHERE data_version=? AND trade_date>=? AND trade_date<=?""",
         (DV, start, end))
bars["trade_date"] = bars["trade_date"].astype(str)

cnt = bars.groupby("symbol").size()
ok = set(cnt[cnt >= MIN_BARS].index)
st = set(q("SELECT symbol FROM instrument WHERE is_st=1")["symbol"])
ok -= st                                   # train.py 剔除 ST
log(f"窗口 {start}~{end}  可用 symbol {len(ok)}（≥{MIN_BARS} 根且非 ST）")

dates = sorted(bars["trade_date"].unique())
lab_dates = dates[:-(H + 1)]
cut = int(len(lab_dates) * 0.8)
train_dates = set(lab_dates[:max(cut - H, 1)])
log(f"交易日 {len(dates)} → 有标签 {len(lab_dates)} → train 段 {len(train_dates)} "
    f"({min(train_dates)} ~ {max(train_dates)})")

bars_tr = bars[bars.symbol.isin(ok) & bars.trade_date.isin(train_dates)]
per = bars_tr.groupby("symbol").size()
feat_rows = (per - 60).clip(lower=0)


def denom(boards):
    syms = [s for s in per.index if str(s)[:3] in boards]
    return int(feat_rows.reindex(syms).fillna(0).sum()), set(syms)


N = {name: denom(b) for name, b in (("star", STAR), ("main", MAIN))}
for k, (n, s) in N.items():
    log(f"  [{k}] symbols={len(s)}  train_df 行数≈{n}")

log("")
log("=== 事件族在 train_df 中的真实覆盖率 ===")
TABLES = {
    "f_is_zt/f_zt_open_times/f_zt_cont": "limit_up_pool",
    "f_lhb_net/f_lhb_buy": "lhb_record",
    "f_main_net/f_super_large_net/f_large_net": "fund_flow_daily",
}
rows = {}
for label, tbl in TABLES.items():
    df = q(f"SELECT trade_date, symbol FROM {tbl} WHERE trade_date>=? AND trade_date<=?",
           (min(train_dates), max(train_dates)))
    if df.empty or "trade_date" not in df.columns:
        log(f"  表 {tbl} 在 train 段 [{min(train_dates)}~{max(train_dates)}] 内**零行** "
            f"→ 该族在 train_df 覆盖率恒为 0（门槛无论如何都过不了）")
        rows[label] = df
        continue
    df["trade_date"] = df["trade_date"].astype(str)
    df = df[df.trade_date.isin(train_dates)]
    rows[label] = df
    for k, (n, syms) in N.items():
        hit = len(df[df.symbol.isin(syms)])
        log(f"  [{k}] {label:44s} rows={hit:6d}  cov={hit/n:.6f}")

log("")
log("=== f_cu_mom_* 覆盖率（按轨道，分母=train_df 行数）===")
ind = q("SELECT symbol, industry FROM instrument WHERE industry IS NOT NULL AND industry!=''")
imap = dict(zip(ind.symbol, ind.industry))
CUR = ("有色金属", "工业金属", "能源金属", "小金属", "有色冶炼", "金属新材料")
KW = ("有色", "金属", "铜", "铝", "钼", "锂", "稀土", "钨", "镍", "钴", "锡", "铅", "锌")
for k, (n, syms) in N.items():
    log(f"  [{k}] denom={n}")
    for lbl, pred in (("现状硬编码", lambda x: x in CUR),
                      ("关键词映射", lambda x: any(w in x for w in KW))):
        hit = [s for s in syms if pred(imap.get(s, ""))]
        r = int(feat_rows.reindex(hit).fillna(0).sum())
        log(f"    {lbl}: 股票 {len(hit)}/{len(syms)}  行覆盖 {r/n:.6f}")
con.close()
