# -*- coding: utf-8 -*-
"""OOS diagnostic from production predictions:
   - daily cross-sectional IC (pred score vs realized forward return), by board
   - top-K equal-weight forward return, by board
   - benchmark 000300 return over the same window
Read-only.
"""
import sqlite3, sys
import numpy as np
import pandas as pd

db = sys.argv[1] if len(sys.argv) > 1 else r"E:\aiq-portable\data\aiq.db"
H = int(sys.argv[2]) if len(sys.argv) > 2 else 20
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
con.text_factory = lambda b: b.decode("utf-8", "replace")

# --- model versions actually used in production, newest first
mv = pd.read_sql("SELECT model_version, COUNT(DISTINCT date) d, MIN(date) a, MAX(date) b, COUNT(*) n "
                 "FROM prediction GROUP BY model_version ORDER BY MAX(date) DESC", con)
print("== prediction model versions\n", mv.to_string(index=False))

pred = pd.read_sql("SELECT symbol, date, model_version, score, rank FROM prediction "
                   "WHERE date >= '2026-07-20'", con)
pred["date"] = pred["date"].astype(str)
pred["symbol"] = pred["symbol"].astype(str).str.zfill(6)
print(f"\npred rows={len(pred)} dates={pred['date'].nunique()} versions={pred['model_version'].nunique()}")

syms = sorted(pred["symbol"].unique())
print("symbols in predictions:", len(syms))
ph = ",".join("?" * len(syms))
bars = pd.read_sql(f"SELECT symbol, trade_date, open, close FROM daily_bar "
                   f"WHERE symbol IN ({ph}) AND trade_date >= '2026-07-01' "
                   f"ORDER BY symbol, trade_date", con, params=syms)
bars["symbol"] = bars["symbol"].astype(str).str.zfill(6)
bars["trade_date"] = bars["trade_date"].astype(str)
print("bar rows:", len(bars))

# forward return: close[t+1+H]/open[t+1]-1  (same convention as labels.py)
fwd = {}
for sym, g in bars.groupby("symbol", sort=False):
    g = g.sort_values("trade_date")
    d = g["trade_date"].to_numpy()
    o = g["open"].astype(float).to_numpy()
    c = g["close"].astype(float).to_numpy()
    n = len(d)
    r = np.full(n, np.nan)
    if n > H + 1:
        entry = o[1:n - H]
        exit_ = c[1 + H:]
        with np.errstate(divide="ignore", invalid="ignore"):
            rr = exit_ / entry - 1.0
        ok = (entry != 0) & np.isfinite(rr) & (np.abs(rr) <= 1.0)
        r[:n - H - 1] = np.where(ok, rr, np.nan)
    fwd[sym] = pd.Series(r, index=d)

fwd_df = pd.DataFrame(fwd).stack().rename("ret_fwd").reset_index()
fwd_df.columns = ["date", "symbol", "ret_fwd"]
m = pred.merge(fwd_df, on=["date", "symbol"], how="inner")
m = m[m["ret_fwd"].notna()]
m["board"] = np.where(m["symbol"].str.startswith(("688", "689")), "STAR",
             np.where(m["symbol"].str.startswith(("300", "301", "302")), "ChiNext", "Main"))
print(f"merged rows={len(m)}  dates={m['date'].nunique()}")

def ic_table(df, label):
    rows = []
    for d, g in df.groupby("date"):
        if len(g) < 30 or g["score"].std() < 1e-12:
            continue
        ic = g["score"].corr(g["ret_fwd"], method="spearman")
        rows.append((d, ic, len(g)))
    if not rows:
        print(f"  {label}: no data"); return
    t = pd.DataFrame(rows, columns=["date", "ic", "n"])
    mean, std = t["ic"].mean(), t["ic"].std(ddof=1)
    print(f"  {label:10s} days={len(t):3d}  IC={mean:+.4f}  ICIR={mean/std if std>1e-9 else 0:+.3f}  "
          f"IC>0占比={(t['ic']>0).mean():.0%}  平均截面={t['n'].mean():.0f}")

print("\n== OOS daily IC (all versions pooled)")
ic_table(m, "ALL")
for b, g in m.groupby("board"):
    ic_table(g, b)

# per model version
print("\n== OOS daily IC by model_version")
for v, g in m.groupby("model_version"):
    ic_table(g, str(v)[:26])

# top-K portfolio forward return
print("\n== top-K equal-weight forward return (per date, per board), K=5")
for b in ("ALL", "STAR", "ChiNext", "Main"):
    g = m if b == "ALL" else m[m["board"] == b]
    rets = []
    for d, gg in g.groupby("date"):
        if len(gg) < 10:
            continue
        top = gg.nlargest(5, "score")
        rets.append(top["ret_fwd"].mean())
    if rets:
        s = pd.Series(rets)
        print(f"  {b:8s} n_days={len(s):3d}  mean_20d={s.mean():+.4%}  median={s.median():+.4%}  "
              f"win={ (s>0).mean():.0%}  cum(equally rolled)={(1+s).prod()-1:+.2%}")
    # bottom-5 for reference
    lows = []
    for d, gg in g.groupby("date"):
        if len(gg) < 10:
            continue
        lows.append(gg.nsmallest(5, "score")["ret_fwd"].mean())
    if lows:
        print(f"           bottom5 mean_20d={pd.Series(lows).mean():+.4%}")

# benchmark
bench = pd.read_sql("SELECT trade_date, close FROM daily_bar WHERE symbol='000300' "
                    "AND trade_date >= '2026-07-01' ORDER BY trade_date", con)
if len(bench) > 2:
    bench["trade_date"] = bench["trade_date"].astype(str)
    b0, b1 = bench["close"].iloc[0], bench["close"].iloc[-1]
    print(f"\n== benchmark 000300  {bench['trade_date'].iloc[0]} -> {bench['trade_date'].iloc[-1]}  "
          f"{(b1/b0-1):+.2%}")
    d0, d1 = m["date"].min(), m["date"].max()
    sub = bench[(bench["trade_date"] >= d0) & (bench["trade_date"] <= d1)]
    if len(sub) > 1:
        print(f"   same window {d0}..{d1}: {(sub['close'].iloc[-1]/sub['close'].iloc[0]-1):+.2%}")

# per-board universe size in predictions
print("\n== prediction coverage by board (mean per date)")
print(m.groupby("board")["symbol"].nunique().to_string())
con.close()
