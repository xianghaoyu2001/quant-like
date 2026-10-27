# -*- coding: utf-8 -*-
"""Data-quality check on the freshly fetched window."""
import sqlite3, sys
import pandas as pd
db = sys.argv[1] if len(sys.argv) > 1 else r"E:\aiq-portable\data\aiq.db"
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
con.text_factory = lambda b: b.decode("utf-8", "replace")
cur = con.cursor()

print("== daily_bar cols:", [r[1] for r in cur.execute('PRAGMA table_info("daily_bar")')])

print("\n== per-date coverage since 2026-09-25")
q = pd.read_sql("SELECT trade_date, COUNT(*) n, COUNT(DISTINCT symbol) s FROM daily_bar "
                "WHERE trade_date>='2026-09-25' GROUP BY trade_date ORDER BY trade_date", con)
print(q.to_string(index=False))

print("\n== source distribution on the new window")
try:
    q2 = pd.read_sql("SELECT trade_date, source, COUNT(*) n FROM daily_bar "
                     "WHERE trade_date>='2026-09-25' GROUP BY trade_date, source "
                     "ORDER BY trade_date, n DESC", con)
    print(q2.to_string(index=False))
except Exception as e:
    print("  no source column / err:", e)

print("\n== board coverage on latest date")
mx = cur.execute("SELECT MAX(trade_date) FROM daily_bar").fetchone()[0]
for pre_group, label in ((("688", "689"), "STAR"), (("300", "301"), "ChiNext"),
                         (("600", "601", "603", "605"), "SH-Main"), (("000", "001", "002", "003"), "SZ-Main")):
    like = " OR ".join([f"symbol LIKE '{p}%'" for p in pre_group])
    n = cur.execute(f"SELECT COUNT(*) FROM daily_bar WHERE trade_date=? AND ({like})", (mx,)).fetchone()[0]
    print(f"  {label:9s} {n}")

print("\n== price-scale sanity: last close before gap vs first after")
# compare 2026-09-29 close (old qfq) to 2026-09-30..10-22 to detect ex-rights discontinuity
df = pd.read_sql(
    "SELECT symbol, trade_date, close, open, volume FROM daily_bar "
    "WHERE trade_date>='2026-09-25' ORDER BY symbol, trade_date", con)
df["trade_date"] = df["trade_date"].astype(str)
piv = df.pivot(index="symbol", columns="trade_date", values="close")
cols = sorted(piv.columns)
print("  available dates:", cols)
if "2026-09-29" in cols:
    later = [c for c in cols if c > "2026-09-29"]
    if later:
        first = later[0]
        sub = piv[["2026-09-29", first]].dropna()
        r = sub[first] / sub["2026-09-29"] - 1
        print(f"  09-29 -> {first}: n={len(r)}  |ret|>21%: {(r.abs()>0.21).sum()}  "
              f"median={r.median():+.2%}")
        big = r[r.abs() > 0.21]
        if len(big):
            print("  suspicious symbols:", list(big.index[:15]))

print("\n== zero/NaN volume rows on new window (suspended markers)")
q3 = pd.read_sql("SELECT trade_date, SUM(CASE WHEN volume IS NULL OR volume=0 THEN 1 ELSE 0 END) zerov, "
                 "COUNT(*) n FROM daily_bar WHERE trade_date>='2026-10-08' GROUP BY trade_date", con)
print(q3.to_string(index=False))
con.close()
