# -*- coding: utf-8 -*-
"""诊断：v2（baostock 统一前复权）里 |日收益|>21% 的行到底是什么。

三种可能：
  A 停牌/缺失缺口跨期（pct_change 按行相邻，跨缺口把多日累计算成单日）
  B 真实除权事件未被复权修正（不应发生：qfq 就是修这个的）
  C 数据本身错误
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore

cfg = load_config()
store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])

df = pd.DataFrame(store.query(
    "SELECT symbol, trade_date, open, high, low, close, preclose_col FROM "
    "(SELECT symbol, trade_date, open, high, low, close, close AS preclose_col "
    " FROM daily_bar WHERE data_version='v2') ORDER BY symbol, trade_date"))
if df.empty:
    print("v2 为空")
    sys.exit(0)
for c in ("open", "high", "low", "close"):
    df[c] = pd.to_numeric(df[c], errors="coerce")
df["prev_close"] = df.groupby("symbol")["close"].shift(1)
df["ret"] = df["close"] / df["prev_close"] - 1
df["prev_date"] = df.groupby("symbol")["trade_date"].shift(1)
df["gap_days"] = (pd.to_datetime(df["trade_date"])
                  - pd.to_datetime(df["prev_date"])).dt.days

big = df[df["ret"].abs() > 0.21].copy()
print(f"v2 内 |日收益|>21% 的行: {len(big)} / {len(df):,}")
print("\n== 按『与上一行的日历间隔』分桶")
print(big.assign(bucket=pd.cut(big["gap_days"], [0, 4, 10, 30, 999],
                               labels=["<=4天(连续)","5-10天","11-30天",">30天"]))
      .groupby("bucket", observed=True).size().rename("行数").to_string())

n_cont = int((big["gap_days"] <= 4).sum())
print(f"\n连续交易日（间隔<=4天）里的真跳变: {n_cont} 行 "
      f"（占全部行的 {n_cont/len(df)*100:.4f}%）")
print("\n== 前 15 条连续交易日的跳变样本")
show = big[big["gap_days"] <= 4].head(15)[
    ["symbol", "prev_date", "trade_date", "prev_close", "close", "ret", "gap_days"]]
print(show.to_string(index=False))

print("\n== 校验：这些行当日最高/最低价相对前收的幅度")
sample = big[big["gap_days"] <= 4].head(15)
for _, r in sample.iterrows():
    hi = r["high"] / r["prev_close"] - 1 if r["prev_close"] else np.nan
    lo = r["low"] / r["prev_close"] - 1 if r["prev_close"] else np.nan
    print(f"  {r['symbol']} {r['trade_date']} 收{ r['ret']:+.2%} "
          f"高{hi:+.2%} 低{lo:+.2%}  → "
          f"{'最高/最低也越界=数据错误' if abs(hi) > 0.21 or abs(lo) > 0.21 else '只有收盘越界'}")
