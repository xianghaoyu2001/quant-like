# -*- coding: utf-8 -*-
"""审计 C-8：triple_barrier 全市场耗时（只读）——A/B 前必须知道它能不能跑满量。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd

from aiq.ml.labels import forward_returns, triple_barrier_labels

DB = "E:/aiq-portable/data/aiq.db"


def main():
    import sqlite3
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    syms = pd.read_sql_query(
        "SELECT symbol FROM daily_bar GROUP BY symbol HAVING COUNT(*)>=500",
        con).symbol.tolist()
    ph = ",".join("?" * len(syms))
    df = pd.read_sql_query(
        f"SELECT symbol, trade_date, open, high, low, close, volume FROM daily_bar "
        f"WHERE symbol IN ({ph}) AND trade_date>='2021-01-01' ORDER BY symbol, trade_date",
        con, params=tuple(syms))
    con.close()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    bars = {s: g.reset_index(drop=True) for s, g in df.groupby("symbol", sort=False)}
    feats = df[["symbol", "trade_date"]].rename(columns={"trade_date": "date"})
    feats = feats.reset_index(drop=True)
    print(f"全市场样本：{len(bars)} 只 / {len(feats)} 行 / 日线 {len(df)} 行")

    t0 = time.time()
    fwd = forward_returns(bars, 20, 0.003)
    t1 = time.time()
    print(f"forward_returns(h=20): {t1 - t0:.1f}s")

    t0 = time.time()
    ret, lab, tag = triple_barrier_labels(bars, feats, 20, 0.10, 0.08, 0.003)
    t1 = time.time()
    print(f"triple_barrier(h=20) : {t1 - t0:.1f}s  有效 {int(np.isfinite(ret).sum())} 行")
    print(f"  label 分布: +1 {int((lab == 1).sum())} / 0 {int((lab == 0).sum())} / "
          f"-1 {int((lab == -1).sum())}")
    print(f"  barrier   : " + "  ".join(
        f"{k}={int((tag == k).sum())}" for k in ("up", "dn", "both", "time", "none")))


if __name__ == "__main__":
    main()
