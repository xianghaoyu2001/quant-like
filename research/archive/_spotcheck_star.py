# -*- coding: utf-8 -*-
"""抽查：star 的 3 笔推荐，打印 入场/出场 日期与价格，核对 +25% 是否真实。"""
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
    "WHERE action='buy' AND profile='star' AND ref_price IS NOT NULL ORDER BY ts"))
print(f"star 推荐 {len(recs)} 条，日期分布：")
print(recs["date"].value_counts().sort_index().to_string())

shown = 0
for _, r in recs.iterrows():
    b = pd.DataFrame(store.query(
        "SELECT trade_date, open, high, low, close FROM daily_bar "
        "WHERE symbol=? AND data_version='v1' ORDER BY trade_date", (r["symbol"],)))
    if b.empty:
        continue
    for c in ("open", "high", "low", "close"):
        b[c] = pd.to_numeric(b[c], errors="coerce")
    idx = b.index[b["trade_date"].astype(str) >= str(r["date"])]
    if len(idx) == 0:
        continue
    i0 = int(idx[0]) + 1
    if i0 >= len(b) or len(b) - i0 < H + 1:
        continue
    entry = b["open"].iloc[i0]
    exit_ = b["close"].iloc[i0 + H]
    print(f"\n{r['symbol']}  推荐日 {r['date']}  ref_price={r['ref_price']}")
    print(f"  入场 {b['trade_date'].iloc[i0]}  open={entry:.2f}")
    print(f"  出场 {b['trade_date'].iloc[i0 + H]}  close={exit_:.2f}")
    print(f"  20日收益 = {exit_/entry-1:+.2%}   （同期 ref→entry: "
          f"{entry/r['ref_price']-1:+.2%}）")
    shown += 1
    if shown >= 3:
        break

print("\n== 对照：同期 STAR 板块（688/689）等权 20 日收益")
q = """SELECT symbol, trade_date, close FROM daily_bar
       WHERE data_version='v1' AND (symbol LIKE '688%' OR symbol LIKE '689%')
         AND trade_date >= '2026-08-01' ORDER BY symbol, trade_date"""
d = pd.DataFrame(store.query(q))
d["close"] = pd.to_numeric(d["close"], errors="coerce")
piv = d.pivot_table(index="trade_date", columns="symbol", values="close")
for start, end in (("2026-08-01", "2026-08-28"), ("2026-09-01", "2026-09-29"),
                   ("2026-09-20", "2026-10-22")):
    if start in piv.index.str[:10].tolist():
        pass
s = piv.loc[(piv.index >= "2026-09-01") & (piv.index <= "2026-10-22")]
if len(s) > 2:
    r = s.iloc[-1] / s.iloc[0] - 1
    print(f"  2026-09-01~10-22 等权收益：中位 {r.median():+.2%}  均值 {r.mean():+.2%}  "
          f"n={r.notna().sum()}")
