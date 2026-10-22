# -*- coding: utf-8 -*-
"""D 审计：引擎 rebalance_threshold 死区（position_frac < threshold 时永不成交）。"""
import sys

sys.path.insert(0, r"E:\ai-quant")

import pandas as pd
from aiq.backtest.engine import run_backtest

DATES = [f"2026-01-{d:02d}" for d in range(5, 16)]


def bars(syms, dates=DATES):
    out = {}
    for s in syms:
        px = pd.Series(10.0, index=dates)
        out[s] = pd.DataFrame({"trade_date": dates, "open": px, "high": px, "low": px,
                               "close": px, "volume": 1e6, "limit_up": px * 2,
                               "limit_down": px * 0.1, "suspended": 0})
    return out


CFG = {"backtest": {"initial_capital": 1_000_000, "commission_rate": 0.0,
                    "min_commission": 0.0, "stamp_tax_rate": 0.0,
                    "transfer_fee_rate": 0.0, "slippage": 0.0,
                    "risk_rules": {"enabled": False, "max_positions": 8}}}


def run(pf, thr=0.05, max_pos=8):
    syms = ["600001", "600002"]
    sig = {"2026-01-05": {"recs": [("600001", 0.9), ("600002", 0.8)],
                          "position_frac": pf, "max_positions": max_pos,
                          "max_frac": 0.15}}
    r = run_backtest(CFG, sig, bars(syms), top_k=5, trade_dates=DATES,
                     rebalance_threshold=thr, max_position=0.3)
    nb = sum(1 for t in r.trades if t["side"] == "buy")
    mv = sum(r.positions_by_date[-1].values())
    print("  position_frac=%.3f  threshold=%.2f  →  buy 笔数=%d  期末股数=%d" % (
        pf, thr, nb, mv))
    return nb


print("=" * 72)
print("engine.py:286  threshold_v = rebalance_threshold * total")
print("engine.py:326-328  diff_val = total*min(w,max_position) - cur_val;")
print("                    if abs(diff_val) < threshold_v: continue  → 永不建仓")
print("=" * 72)
run(0.08)    # bull
run(0.05)    # neutral（恰好等于阈值 → 靠浮点相等逃过）
run(0.03)    # bear
run(0.015)   # bear + 宽度减半
run(0.03, thr=0.01)
print()
print("结论：bear 档 position_frac=0.03 < 阈值 0.05 → 回测里熊市**从不建仓**；")
print("      熊市+宽度减半(0.015) 更不可能。neural 档 0.05 与阈值相等，" )
print("      仅因 abs(0.05*total) < 0.05*total 为 False 才成交（浮点脆弱）。")
