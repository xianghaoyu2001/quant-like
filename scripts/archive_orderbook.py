# -*- coding: utf-8 -*-
"""盘中 5 档盘口归档：每 30 分钟抓取全市场主板块快照并落 parquet。

用途：为"盘中选股"模型积累盘口历史（新浪原始接口含 bid1-5/ask1-5）。
落盘：E:\aiq-portable\data\intraday\<YYYYMMDD>\snap_<HHMM>.parquet
"""
from __future__ import annotations
import sqlite3, sys, datetime
from pathlib import Path
import pandas as pd

sys.path.insert(0, r"E:\ai-quant")
from aiq.data.orderbook import fetch_orderbook

CFG_DB = Path(r"E:\aiq-portable\data\aiq.db")
OUT = Path(r"E:\aiq-portable\data\intraday")
BOARDS = ("600","601","603","605","000","001","002","003")

def main() -> int:
    now = datetime.datetime.now()
    if now.weekday() >= 5:
        print("weekend skip"); return 0
    con = sqlite3.connect(f"file:{CFG_DB}?mode=ro", uri=True)
    try:
        inst = pd.read_sql_query("select symbol, board from instrument where status='active'", con)
    except Exception as e:
        print("instrument query failed:", e); return 1
    syms = [str(s).zfill(6) for s, b in zip(inst["symbol"], inst["board"])
            if str(b)[:3] in BOARDS]
    if not syms:
        print("empty universe"); return 1
    df = fetch_orderbook(syms)
    if df is None or df.empty:
        print("empty orderbook"); return 1
    df["ts"] = now.strftime("%Y-%m-%d %H:%M:%S")
    day = now.strftime("%Y%m%d"); hhmm = now.strftime("%H%M")
    d = OUT / day; d.mkdir(parents=True, exist_ok=True)
    p = d / f"snap_{hhmm}.parquet"
    df.to_parquet(p, index=False)
    print(f"saved {p} rows={len(df)}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
