# -*- coding: utf-8 -*-
"""用历史推荐实测两件事（只读）：

1. **延迟/追高到底吃多少收益**：信号价 → 当日收盘 → 次日开盘 → 次日收盘，
   四种入场口径下各自的 20 日前向收益，并按"当日已涨/已跌幅度"分桶看追高代价。
2. **止盈止损是否合理**：每笔交易在持有窗口内的
   最大不利偏移（MAE）/ 最大有利偏移（MFE），
   判断现有 -12%/-8% 止损会不会被噪声打掉、+15%/+10% 移动止盈会不会过早离场。

口径与训练一致：入场 T+1 open、持有 h=20 交易日、出场 close。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore

H = 20
cfg = load_config()
store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])

recs = pd.DataFrame(store.query(
    "SELECT symbol, substr(ts,1,10) date, ref_price, profile FROM recommendation "
    "WHERE action='buy' AND ref_price IS NOT NULL ORDER BY ts"))
if recs.empty:
    print("无历史买入推荐")
    sys.exit(0)
for c in ("ref_price",):
    recs[c] = pd.to_numeric(recs[c], errors="coerce")
print(f"历史买入推荐 {len(recs)} 条 / {recs['symbol'].nunique()} 只 / "
      f"{recs['date'].min()} ~ {recs['date'].max()}")

rows = []
for _, r in recs.iterrows():
    bars = pd.DataFrame(store.query(
        "SELECT trade_date, open, high, low, close FROM daily_bar "
        "WHERE symbol=? AND trade_date>=? AND data_version='v1' "
        "ORDER BY trade_date LIMIT ?", (r["symbol"], r["date"], H + 3)))
    if len(bars) < 6:
        continue
    for c in ("open", "high", "low", "close"):
        bars[c] = pd.to_numeric(bars[c], errors="coerce")
    bars = bars[bars["close"] > 0].reset_index(drop=True)
    if len(bars) < 6:
        continue
    t0 = bars.iloc[0]
    win = bars.iloc[1:H + 2]                     # T+1 .. T+1+h
    if len(win) < 5:
        continue
    e_open = win.iloc[0]["open"]
    e_close_prev = t0["close"]                    # 当日收盘入场（"我等了几小时才买"）
    if not (e_open and e_open > 0 and e_close_prev > 0):
        continue
    exit_close = win.iloc[min(H, len(win) - 1)]["close"]
    # 四种入场口径的 20 日收益
    r_signal = exit_close / r["ref_price"] - 1 if r["ref_price"] else np.nan
    r_t_close = exit_close / e_close_prev - 1
    r_t1_open = exit_close / e_open - 1
    r_t1_close = (exit_close / win.iloc[min(1, len(win) - 1)]["close"] - 1
                  if len(win) > 1 else np.nan)
    # 持有窗口内的 MAE / MFE（相对 T+1 开盘入场价）
    mae = win["low"].min() / e_open - 1
    mfe = win["high"].max() / e_open - 1
    rows.append({
        "symbol": r["symbol"], "date": r["date"], "profile": r.get("profile"),
        "ref_price": r["ref_price"], "move_same_day": e_close_prev / r["ref_price"] - 1,
        "r_signal": r_signal, "r_t_close": r_t_close,
        "r_t1_open": r_t1_open, "r_t1_close": r_t1_close,
        "mae": mae, "mfe": mfe, "r_20": r_t1_open,
    })

d = pd.DataFrame(rows).dropna(subset=["r_20"])
print(f"可评估 {len(d)} 笔\n")

print("== 1) 四种入场口径的 20 日收益（均值 / 中位 / 胜率）")
for col, name in (("r_signal", "信号价立刻买（含当日已走完的涨幅）"),
                  ("r_t_close", "等几小时→当日收盘买"),
                  ("r_t1_open", "次日开盘买（=训练假设）"),
                  ("r_t1_close", "再晚一天→次日收盘买")):
    s = d[col].dropna()
    print(f"  {name:32s} 均值 {s.mean():+.2%}  中位 {s.median():+.2%}  "
          f"胜率 {(s>0).mean():.0%}  n={len(s)}")

print("\n== 2) 追高代价：按『信号价→当日收盘』的涨跌幅分桶，看之后的 20 日收益")
d["bucket"] = pd.cut(d["move_same_day"],
                     [-1, -0.03, -0.01, 0.01, 0.03, 1],
                     labels=["跌>3%", "跌1-3%", "±1%", "涨1-3%", "涨>3%"])
for b, g in d.groupby("bucket", observed=True):
    print(f"  当日 {b:8s} n={len(g):3d}  "
          f"收盘买→20日 {g['r_t_close'].mean():+.2%}  "
          f"次日开盘买→20日 {g['r_t1_open'].mean():+.2%}  "
          f"胜率 {(g['r_t1_open']>0).mean():.0%}")

print("\n== 3) 止损会不会被噪声打掉（相对 T+1 开盘入场价）")
for th in (0.08, 0.12):
    hit = d["mae"] <= -th
    print(f"  止损 -{th:.0%}: 触发 {hit.sum()}/{len(d)} = {hit.mean():.0%}  "
          f"其中最终 20 日收益为正的（=被噪声打掉的假止损）"
          f"{(hit & (d['r_20'] > 0)).sum()} 笔 "
          f"({(hit & (d['r_20']>0)).sum()/max(hit.sum(),1):.0%})")
    print(f"      触发者的 20 日收益均值 {d.loc[hit,'r_20'].mean():+.2%}；"
          f"未触发者 {d.loc[~hit,'r_20'].mean():+.2%}")

print("\n== 4) 止盈空间够不够（MFE 分布）")
for q in (0.25, 0.5, 0.75, 0.9):
    print(f"  MFE p{int(q*100)} = {d['mfe'].quantile(q):+.2%}")
print(f"  曾经涨到 ≥+10% 的: {(d['mfe']>=0.10).mean():.0%}；"
      f"≥+15%: {(d['mfe']>=0.15).mean():.0%}；≥+20%: {(d['mfe']>=0.20).mean():.0%}")
print(f"  最终 20 日收益 < MFE 的占比 "
      f"{(d['r_20'] < d['mfe']).mean():.0%}（越高说明回吐越多、移动止盈越有意义）")

print("\n== 5) 盈亏比与期望（以训练口径 -12% 止损、+15% 移动止盈模拟）")
for sl, tp in ((0.12, 0.15), (0.08, 0.10)):
    stopped = d["mae"] <= -sl
    # 粗略：先触止损记 -sl，否则记 20 日实际收益（未模拟盘中先后顺序）
    sim = np.where(stopped, -sl, d["r_20"])
    print(f"  止损{sl:.0%}/止盈参考{tp:.0%}: 期望 {np.mean(sim):+.2%}  "
          f"胜率 {(sim>0).mean():.0%}  n={len(sim)}")
