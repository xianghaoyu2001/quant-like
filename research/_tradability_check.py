# -*- coding: utf-8 -*-
"""可交易性检验：模型 top-K 里有多少在"标签假设的入场时点"其实买不到。

标签假设：T+1 开盘入场（close_{t+1+h}/open_{t+1}-1）。
A 股现实：T+1 一字涨停开盘买不到；停牌买不到；T+1 开盘价已封在涨停也买不到。

只读。用 v1、按 (symbol, trade_date) 正确排序。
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

recs = pd.DataFrame(store.query(
    "SELECT symbol, substr(ts,1,10) date, ref_price, profile FROM recommendation "
    "WHERE action='buy' AND ref_price IS NOT NULL ORDER BY ts"))
print(f"历史买入推荐 {len(recs)} 条")

rows = []
for _, r in recs.iterrows():
    b = pd.DataFrame(store.query(
        "SELECT trade_date, open, high, low, close, limit_up, limit_down, suspended "
        "FROM daily_bar WHERE symbol=? AND data_version='v1' AND trade_date>=? "
        "ORDER BY trade_date LIMIT 3", (r["symbol"], r["date"])))
    if len(b) < 2:
        continue
    for c in ("open", "high", "low", "close", "limit_up", "limit_down"):
        b[c] = pd.to_numeric(b[c], errors="coerce")
    t1 = b.iloc[1]                       # T+1 = 标签假设的入场日
    lu = t1["limit_up"]
    op = t1["open"]
    # 判定"开盘买不到"：①停牌 ②开盘价 >= 涨停价×0.998（一字/接近一字涨停）
    susp = int(t1["suspended"] or 0) == 1
    locked = bool(np.isfinite(lu) and lu > 0 and np.isfinite(op)
                  and op >= lu * 0.998)
    # 全天封死（最高==最低==涨停）更严格
    sealed = bool(locked and np.isfinite(t1["low"]) and t1["low"] >= lu * 0.998)
    rows.append({"symbol": r["symbol"], "date": r["date"], "profile": r["profile"],
                 "susp": susp, "locked": locked, "sealed": sealed})

d = pd.DataFrame(rows)
print(f"可判定 {len(d)} 条\n")
print("== T+1 开盘可交易性")
print(f"  停牌                    {d['susp'].sum():3d}  {d['susp'].mean():.1%}")
print(f"  开盘即封涨停（买不到）    {d['locked'].sum():3d}  {d['locked'].mean():.1%}")
print(f"  其中全天一字（更确定）    {d['sealed'].sum():3d}  {d['sealed'].mean():.1%}")
bad = d["susp"] | d["locked"]
print(f"  **合计不可成交**        {bad.sum():3d}  {bad.mean():.1%}")
print("\n== 按轨")
for pf, g in d.groupby("profile"):
    print(f"  {pf}: n={len(g)}  不可成交 {(g['susp']|g['locked']).sum()} "
          f"({(g['susp']|g['locked']).mean():.1%})")

print("\n== 对照：全市场基准（同期所有股票，T+1 开盘封涨停的比例）")
base = pd.DataFrame(store.query(
    "SELECT trade_date, COUNT(*) n, "
    "SUM(CASE WHEN limit_up>0 AND open>=limit_up*0.998 THEN 1 ELSE 0 END) locked "
    "FROM daily_bar WHERE data_version='v1' AND trade_date>='2026-07-01' "
    "AND trade_date<='2026-10-22' GROUP BY trade_date ORDER BY trade_date"))
base["rate"] = base["locked"] / base["n"]
print(f"  同期每日『开盘封涨停』占比：均值 {base['rate'].mean():.2%}  "
      f"最高 {base['rate'].max():.2%}")
print(f"  我们的 top-K 里是 {d['locked'].mean():.1%} → "
      f"约 {d['locked'].mean()/max(base['rate'].mean(),1e-9):.1f}× 基准")
