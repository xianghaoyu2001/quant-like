# -*- coding: utf-8 -*-
"""002064 全景：各周期信号/排名、技术位置、特征值、估值。只读。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore

SYM = "002064"
cfg = load_config()
store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])

print("== 1) 今日各周期信号 + 在该周期 main 池里的 ml 排名")
for r in store.query(
        "SELECT cycle_id, substr(ts,12,5) t, action, ml_score, final_score, confidence, "
        "reasons FROM signal WHERE symbol=? AND ts>='2026-10-23' ORDER BY ts", (SYM,)):
    pool = store.query(
        "SELECT symbol, ml_score FROM signal WHERE cycle_id=? AND profile='main' "
        "AND ml_score IS NOT NULL ORDER BY ml_score DESC", (r["cycle_id"],))
    rank = next((i + 1 for i, p in enumerate(pool) if p["symbol"] == SYM), None)
    print(f"  {r['t']}  action={r['action']:4s} ml={r['ml_score']:.4f} "
          f"final={r['final_score']:.3f} conf={r['confidence']} "
          f"ML排名 {rank}/{len(pool)}")
    print(f"       reasons: {(r['reasons'] or '')[:160]}")

print("\n== 2) 技术位置（截至 2026-10-22 收盘）")
b = pd.DataFrame(store.query(
    "SELECT trade_date, open, high, low, close, volume, amount FROM daily_bar "
    "WHERE symbol=? AND data_version='v1' ORDER BY trade_date", (SYM,)))
for c in ("open", "high", "low", "close", "volume", "amount"):
    b[c] = pd.to_numeric(b[c], errors="coerce")
last = b["close"].iloc[-1]
for n in (5, 10, 20, 60):
    ma = b["close"].tail(n).mean()
    print(f"  MA{n:<3} {ma:7.2f}   收盘/MA{n} = {last/ma-1:+.2%}")
for n in (5, 10, 20, 60):
    if len(b) > n:
        print(f"  {n}日涨跌 {b['close'].iloc[-1]/b['close'].iloc[-1-n]-1:+.2%}", end="")
    print()
lo20, hi20 = b["low"].tail(20).min(), b["high"].tail(20).max()
print(f"  20日区间 {lo20:.2f} ~ {hi20:.2f}，当前位置 {(last-lo20)/(hi20-lo20):.0%} 分位")
print(f"  近60日最高 {b['high'].tail(60).max():.2f}（回撤 {last/b['high'].tail(60).max()-1:+.2%}）")
print(f"  成交额近5日均 {b['amount'].tail(5).mean()/1e8:.2f} 亿"
      f"  近60日均 {b['amount'].tail(60).mean()/1e8:.2f} 亿"
      f"  量比 {b['amount'].tail(5).mean()/b['amount'].tail(60).mean():.2f}")

print("\n== 3) 关键特征（最近一次特征快照不可得，这里按日线重算近似）")
close = b["close"]
ret = close.pct_change()
print(f"  20日收益 {close.iloc[-1]/close.iloc[-21]-1:+.2%}   "
      f"60日收益 {close.iloc[-1]/close.iloc[-61]-1:+.2%}")
print(f"  20日年化波动 {ret.tail(20).std()*np.sqrt(252):.1%}   "
      f"60日年化波动 {ret.tail(60).std()*np.sqrt(252):.1%}")
print(f"  max 单日涨跌(近20) {ret.tail(20).max():+.2%} / {ret.tail(20).min():+.2%}")

print("\n== 4) 估值与行业")
v = store.query_one(
    "SELECT trade_date, pe_ttm, pb_mrq, ps_ttm, turnover_rate, market_cap FROM "
    "daily_valuation WHERE symbol=? ORDER BY trade_date DESC LIMIT 1", (SYM,))
print(f"  {v}")
ins = store.query_one(
    "SELECT name, industry FROM instrument WHERE symbol=?", (SYM,)) if True else None
print(f"  instrument: {ins}")
fund = store.query_one(
    "SELECT report_date, roe, net_margin, revenue_yoy FROM fundamental WHERE symbol=? "
    "ORDER BY report_date DESC LIMIT 1", (SYM,))
print(f"  最近财报: {fund}")
