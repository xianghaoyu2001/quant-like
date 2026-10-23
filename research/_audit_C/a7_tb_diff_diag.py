# -*- coding: utf-8 -*-
"""审计 C-7：triple-barrier 与 forward_returns 在真实数据上的差异归因（只读）。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd

from aiq.ml.labels import forward_returns, triple_barrier_labels

DB = "E:/aiq-portable/data/aiq.db"
COST = 0.003


def load(con, n_sym=300, start="2024-01-01"):
    syms = pd.read_sql_query(
        "SELECT symbol FROM daily_bar WHERE trade_date>=? GROUP BY symbol "
        f"HAVING COUNT(*)>=300 ORDER BY symbol", con, params=(start,))["symbol"].tolist()
    step = max(1, len(syms) // n_sym)
    syms = syms[::step][:n_sym]
    ph = ",".join("?" * len(syms))
    df = pd.read_sql_query(
        f"SELECT symbol, trade_date, open, high, low, close, volume FROM daily_bar "
        f"WHERE symbol IN ({ph}) AND trade_date>=? ORDER BY symbol, trade_date",
        con, params=(*syms, start))
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    bars = {s: g.reset_index(drop=True) for s, g in df.groupby("symbol", sort=False)}
    feats = df[["symbol", "trade_date"]].rename(columns={"trade_date": "date"})
    return bars, feats.reset_index(drop=True), df


def main():
    import sqlite3
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    bars, feats, df = load(con)
    con.close()
    h = 5
    print(f"{len(bars)} 只 / {len(feats)} 行")

    # 日线质量：high/low/volume 异常
    for c in ("high", "low", "close", "open", "volume"):
        v = pd.to_numeric(df[c], errors="coerce")
        bad = (~np.isfinite(v)) | (v <= 0)
        print(f"  {c:<7} NaN/<=0: {int(bad.sum())} ({bad.mean()*100:.4f}%)")
    vol0 = (pd.to_numeric(df["volume"], errors="coerce") <= 0)
    print(f"  volume<=0 的 bar: {int(vol0.sum())} ({vol0.mean()*100:.4f}%)")

    ret_w, lab_w, tag_w = triple_barrier_labels(bars, feats, h, 0.99, 0.99, COST)
    fwd = forward_returns(bars, h, COST)
    f_ret = np.full(len(feats), np.nan)
    pos_all = np.full(len(feats), -1, dtype=int)
    for sym, idxs in feats.groupby("symbol").groups.items():
        g = fwd.get(sym)
        if g is None:
            continue
        bdates, sret, _v = g
        ii = np.asarray(list(idxs))
        pos = np.searchsorted(bdates, pd.to_datetime(feats.loc[ii, "date"]).values,
                              side="right") - 1
        ok = pos >= 0
        f_ret[ii[ok]] = sret[pos[ok]]
        pos_all[ii[ok]] = pos[ok]

    m = np.isfinite(ret_w) & np.isfinite(f_ret)
    d = np.where(m, np.abs(ret_w - f_ret), 0.0)
    print(f"\n可比 {int(m.sum())} 行；|diff|>1e-9 的 {int((d > 1e-9).sum())} 行 "
          f"({(d > 1e-9).sum() / max(int(m.sum()), 1) * 100:.4f}%)")

    # 归因 A：窗口末根 bar 是否可交易
    bad_last = 0
    bad_any = 0
    n_hold = h + 1
    for sym, g in feats.groupby("symbol"):
        b = bars[sym].sort_values("trade_date")
        n = len(b)
        p_max = n - n_hold - 1
        idxs = np.asarray(g.index)
        pos = pos_all[idxs]
        ok = (pos >= 0) & (pos <= p_max)
        if not ok.any():
            continue
        p = pos[ok]
        hi = b["high"].astype(float).to_numpy()
        lo = b["low"].astype(float).to_numpy()
        vo = b["volume"].astype(float).to_numpy()
        use = (np.isfinite(hi) & np.isfinite(lo) & (vo > 0) & (hi > 0) & (lo > 0))
        w = np.lib.stride_tricks.sliding_window_view(use, n_hold)[p + 1]
        bad_last += int((~w[:, -1]).sum())
        bad_any += int((~w.all(axis=1)).sum())
    print(f"  窗口末根 bar 不可交易：{bad_last} 行；窗口内任一根不可交易：{bad_any} 行")

    # 归因 B：抽样看差异行的具体数值
    worst = np.argsort(-d)[:6]
    print("\n  最大差异样本：")
    for i in worst:
        row = feats.loc[i]
        sym = row["symbol"]
        b = bars[sym].sort_values("trade_date").reset_index(drop=True)
        p = pos_all[i]
        print(f"   {sym} {row['date']}  p={p}  tb={ret_w[i]:.6f} fwd={f_ret[i]:.6f} "
              f"tag={tag_w[i]}  窗口末close={b['close'].iloc[p + n_hold]:.4f} "
              f"entry_open={b['open'].iloc[p + 1]:.4f} "
              f"末根vol={b['volume'].iloc[p + n_hold]:.0f}")


if __name__ == "__main__":
    main()
