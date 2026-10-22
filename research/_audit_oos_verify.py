# -*- coding: utf-8 -*-
"""Verify: (1) index 000300 coverage, (2) market-wide forward return sanity,
(3) dedup one model version per date, (4) IC and decile spread, (5) per-board."""
import sqlite3, sys
import numpy as np
import pandas as pd

db = sys.argv[1] if len(sys.argv) > 1 else r"E:\aiq-portable\data\aiq.db"
H = 20
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
con.text_factory = lambda b: b.decode("utf-8", "replace")

print("== index-like symbols in daily_bar")
for r in con.execute("SELECT symbol, COUNT(*), MIN(trade_date), MAX(trade_date) FROM daily_bar "
                     "WHERE symbol LIKE '000%' AND length(symbol)=6 GROUP BY symbol "
                     "ORDER BY COUNT(*) DESC LIMIT 5"):
    print("  ", r)
print("\n== 000300 tail")
for r in con.execute("SELECT trade_date, open, close, volume FROM daily_bar WHERE symbol='000300' "
                     "ORDER BY trade_date DESC LIMIT 5"):
    print("  ", r)
print("\n== all-symbol max date & count on max date")
print("  ", con.execute("SELECT MAX(trade_date) FROM daily_bar").fetchone())
print("  ", con.execute("SELECT trade_date, COUNT(*) FROM daily_bar GROUP BY trade_date "
                        "ORDER BY trade_date DESC LIMIT 5").fetchall())

# predictions dedup: one version per date (the one with most rows = the decision model)
pred = pd.read_sql("SELECT symbol, date, model_version, ts, score FROM prediction "
                   "WHERE date>='2026-07-25'", con)
pred["date"] = pred["date"].astype(str)
pred["symbol"] = pred["symbol"].astype(str).str.zfill(6)
cnt = pred.groupby(["date", "model_version"]).size().rename("n").reset_index()
best = cnt.sort_values(["date", "n"], ascending=[True, False]).groupby("date").head(1)
keep = set(zip(best["date"], best["model_version"]))
pred = pred[[ (d, v) in keep for d, v in zip(pred["date"], pred["model_version"]) ]]
print(f"\npred after dedup: rows={len(pred)} dates={pred['date'].nunique()}")
print(pred.groupby("date")["model_version"].first().to_string())

syms = sorted(pred["symbol"].unique())
ph = ",".join("?" * len(syms))
bars = pd.read_sql(f"SELECT symbol, trade_date, open, close FROM daily_bar "
                   f"WHERE symbol IN ({ph}) AND trade_date>='2026-06-01' ORDER BY symbol, trade_date",
                   con, params=syms)
bars["symbol"] = bars["symbol"].astype(str).str.zfill(6)
bars["trade_date"] = bars["trade_date"].astype(str)

fwd = {}
for sym, g in bars.groupby("symbol", sort=False):
    g = g.sort_values("trade_date")
    d = g["trade_date"].to_numpy(); o = g["open"].astype(float).to_numpy(); c = g["close"].astype(float).to_numpy()
    n = len(d); r = np.full(n, np.nan)
    if n > H + 1:
        entry = o[1:n - H]; exit_ = c[1 + H:]
        with np.errstate(divide="ignore", invalid="ignore"):
            rr = exit_ / entry - 1.0
        ok = (entry != 0) & np.isfinite(rr) & (np.abs(rr) <= 1.0)
        r[:n - H - 1] = np.where(ok, rr, np.nan)
    fwd[sym] = pd.Series(r, index=d)
fwd_df = pd.DataFrame(fwd).stack().rename("ret_fwd").reset_index()
fwd_df.columns = ["date", "symbol", "ret_fwd"]
m = pred.merge(fwd_df, on=["date", "symbol"], how="inner").dropna(subset=["ret_fwd", "score"])
m["board"] = np.where(m["symbol"].str.startswith(("688", "689")), "STAR",
             np.where(m["symbol"].str.startswith(("300", "301", "302")), "ChiNext", "Main"))
print(f"\nmerged={len(m)} dates={m['date'].nunique()}")

print("\n== universe-wide 20d forward return (all pred symbols) by date")
u = m.groupby("date")["ret_fwd"].agg(["mean", "median", "count"])
print(u.to_string())

print("\n== IC (dedup, per board)")
for b in ("ALL", "STAR", "ChiNext", "Main"):
    g = m if b == "ALL" else m[m["board"] == b]
    ics = []
    for d, gg in g.groupby("date"):
        if len(gg) < 30 or gg["score"].std() < 1e-12: continue
        ics.append(gg["score"].corr(gg["ret_fwd"], method="spearman"))
    s = pd.Series(ics)
    print(f"  {b:8s} days={len(s):3d} IC={s.mean():+.4f} ICIR={s.mean()/s.std(ddof=1) if len(s)>1 else 0:+.3f} IC>0={ (s>0).mean():.0%}")

print("\n== decile analysis (score deciles -> mean 20d fwd return), pooled")
m["dec"] = m.groupby("date")["score"].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
dec = m.groupby("dec")["ret_fwd"].agg(["mean", "count"])
dec["mean_%"] = (dec["mean"] * 100).round(2)
print(dec[["mean_%", "count"]].to_string())
print(f"  top-minus-bottom decile spread = {(dec['mean'].iloc[-1]-dec['mean'].iloc[0])*100:+.2f} pp")

print("\n== board-conditional decile spread")
for b in ("STAR", "ChiNext", "Main"):
    g = m[m["board"] == b].copy()
    g["dec"] = g.groupby("date")["score"].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    dd = g.groupby("dec")["ret_fwd"].mean()
    print(f"  {b:8s} top={dd.iloc[-1]*100:+.2f}%  bottom={dd.iloc[0]*100:+.2f}%  spread={(dd.iloc[-1]-dd.iloc[0])*100:+.2f}pp  "
          f"board_mean={g['ret_fwd'].mean()*100:+.2f}%")

print("\n== top5 by score per date, per board: mean / win / vs board mean")
for b in ("ALL", "STAR", "ChiNext", "Main"):
    g = m if b == "ALL" else m[m["board"] == b]
    recs = []
    for d, gg in g.groupby("date"):
        if len(gg) < 20: continue
        top = gg.nlargest(5, "score")
        recs.append((d, top["ret_fwd"].mean(), gg["ret_fwd"].mean(), gg["ret_fwd"].median()))
    t = pd.DataFrame(recs, columns=["date", "top5", "board_mean", "board_med"])
    alpha = t["top5"] - t["board_med"]
    print(f"  {b:8s} top5={t['top5'].mean()*100:+.2f}%  board_med={t['board_med'].mean()*100:+.2f}%  "
          f"alpha_vs_median={alpha.mean()*100:+.2f}pp  win(top5>0)={(t['top5']>0).mean():.0%}  "
          f"win(alpha>0)={(alpha>0).mean():.0%}")
con.close()
