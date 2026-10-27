# -*- coding: utf-8 -*-
"""验证 cap_log_rep（股本锚定重建的 log 流通市值）是否救回了 2026-10 的市值维度。

对照：
  - 现状 source：daily_valuation.market_cap（东财快照，8-07 后被封）
  - 重建     ：shares_asof × close
按月统计覆盖率。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore
from aiq.features.extra_factors import _add_cap_log_rep

cfg = load_config()
store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])

# 构造目标键：取一段有代表性的股票 × 最近 5 个月的交易日
syms = [r["symbol"] for r in store.query(
    "SELECT DISTINCT symbol FROM daily_bar WHERE trade_date='2026-10-22' "
    "ORDER BY symbol LIMIT 300")]
dates = [r["trade_date"] for r in store.query(
    "SELECT DISTINCT trade_date FROM daily_bar WHERE trade_date>='2026-06-01' "
    "ORDER BY trade_date")]
frame = pd.DataFrame([{"symbol": s, "date": d} for s in syms for d in dates])
print(f"目标键 {len(frame):,} 行（{len(syms)} 只 × {len(dates)} 日）")

out = _add_cap_log_rep(frame.copy(), store)
if "f_cap_log_rep" not in out.columns:
    print("!! 未生成 f_cap_log_rep")
    sys.exit(1)

out["ym"] = out["date"].str[:7]
print("\n== 重建列 f_cap_log_rep 按月覆盖")
g = out.groupby("ym")["f_cap_log_rep"]
print(g.apply(lambda s: f"{s.notna().sum()}/{len(s)} = {s.notna().mean():.1%}").to_string())

print("\n== 现状源 daily_valuation.market_cap 按月覆盖（同批股票）")
q = """SELECT v.trade_date d, COUNT(*) n,
              SUM(CASE WHEN v.market_cap IS NOT NULL THEN 1 ELSE 0 END) mc
       FROM daily_valuation v
       WHERE v.symbol IN ({}) AND v.trade_date>='2026-06-01'
       GROUP BY v.trade_date""".format(",".join("?" * len(syms)))
df = pd.DataFrame(store.query(q, tuple(syms)))
df["ym"] = df["d"].str[:7]
agg = df.groupby("ym").agg(n=("n", "sum"), mc=("mc", "sum"))
agg["cov"] = (agg["mc"] / agg["n"]).map(lambda x: f"{x:.1%}")
print(agg.to_string())

print("\n== 数值合理性（重建列）")
v = out["f_cap_log_rep"].dropna()
print(f"  n={len(v):,}  min={v.min():.2f}  p50={v.median():.2f}  max={v.max():.2f}")
print(f"  对应市值（元）：最小 {np.exp(v.min()):,.0f}  中位 {np.exp(v.median()):,.0f}  "
      f"最大 {np.exp(v.max()):,.0f}")
