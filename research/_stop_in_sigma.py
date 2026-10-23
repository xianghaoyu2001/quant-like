# -*- coding: utf-8 -*-
"""止损的"σ 距离"检验：固定百分比止损对不同波动的股票是否等价。只读。

逻辑：20 日持有期的波动 σ_h ≈ σ_daily × sqrt(20)。若止损 = -8%，
则它在 σ 意义上等于 0.08 / σ_h。若该值在个股间差异很大，
"固定百分比止损"就不是等风险规则 —— 这是仓位按波动率归一化的直接依据。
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
SL = {"star": 0.12, "main": 0.08}

recs = pd.DataFrame(store.query(
    "SELECT symbol, substr(ts,1,10) date, ref_price, profile FROM recommendation "
    "WHERE action='buy' AND ref_price IS NOT NULL ORDER BY ts"))

rows = []
for _, r in recs.iterrows():
    if r["profile"] not in SL:
        continue
    b = pd.DataFrame(store.query(
        "SELECT trade_date, open, high, low, close FROM daily_bar "
        "WHERE symbol=? AND data_version='v1' AND trade_date<=? "
        "ORDER BY trade_date DESC LIMIT 61", (r["symbol"], r["date"])))
    if len(b) < 61:
        continue
    b = b.iloc[::-1]
    for c in ("open", "high", "low", "close"):
        b[c] = pd.to_numeric(b[c], errors="coerce")
    ret = b["close"].pct_change().dropna()
    if len(ret) < 40:
        continue
    sig_d = float(ret.tail(60).std())
    sig_h = sig_d * np.sqrt(H)              # 20 日持有期波动
    if not np.isfinite(sig_h) or sig_h <= 0:
        continue
    rows.append({"symbol": r["symbol"], "profile": r["profile"],
                 "sig_d": sig_d, "sig_h": sig_h,
                 "stop_sigma": SL[r["profile"]] / sig_h})

d = pd.DataFrame(rows)
print(f"样本 {len(d)} 笔（有 60 日历史）\n")

print("== 日波动率分布（年化）")
for q in (0.10, 0.25, 0.50, 0.75, 0.90):
    v = d["sig_d"].quantile(q) * np.sqrt(252)
    print(f"  p{int(q*100):<3} {v:.1%}")
print(f"  最极端：最低 {d['sig_d'].min()*np.sqrt(252):.1%}  "
      f"最高 {d['sig_d'].max()*np.sqrt(252):.1%}  "
      f"（差 {d['sig_d'].max()/d['sig_d'].min():.1f} 倍）")

print("\n== 固定止损相当于多少 σ（20 日持有期）")
print(f"  中位 {d['stop_sigma'].median():.2f}σ")
for q in (0.10, 0.25, 0.50, 0.75, 0.90):
    print(f"  p{int(q*100):<3} {d['stop_sigma'].quantile(q):.2f}σ")
print(f"  止损距离 <1σ（易被噪声打掉）的占比: {(d['stop_sigma']<1).mean():.1%}")
print(f"  止损距离 <0.8σ 的占比:            {(d['stop_sigma']<0.8).mean():.1%}")
print(f"  止损距离 >2σ（几乎不会触发）的占比: {(d['stop_sigma']>2).mean():.1%}")

print("\n== 按轨")
for pf, g in d.groupby("profile"):
    print(f"  {pf}: n={len(g)}  止损={SL[pf]:.0%}  "
          f"σ 距离 中位 {g['stop_sigma'].median():.2f}  "
          f"<1σ 占 {(g['stop_sigma']<1).mean():.0%}")

print("\n== 结论：若要把每笔风险归一化，仓位应 ∝ 1/σ")
med = d["sig_h"].median()
d["size_mult"] = med / d["sig_h"]
print(f"  以中位 σ_h={med:.2%} 为基准，等风险仓位系数分布：")
for q in (0.10, 0.50, 0.90):
    print(f"    p{int(q*100):<3} {d['size_mult'].quantile(q):.2f}×")
print(f"  最激进（σ 最小）需要放大 {d['size_mult'].max():.2f}×，"
      f"最保守需要缩小 {d['size_mult'].min():.2f}×")
