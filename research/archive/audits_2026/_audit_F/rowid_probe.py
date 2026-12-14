import sqlite3
con = sqlite3.connect(r"file:E:\aiq-portable\data\aiq.db?mode=ro", uri=True)
con.row_factory = sqlite3.Row
print("=== 各交易日：行数 / 最大 rowid / 最小 rowid ===")
for r in con.execute("SELECT trade_date, COUNT(*) n, MIN(rowid) lo, MAX(rowid) hi FROM daily_bar "
                     "GROUP BY trade_date ORDER BY trade_date DESC LIMIT 8"):
    print(dict(r))
print("\n=== 09-29/09-30 是否有主板/科创（非 000 段）===")
for d in ('2026-09-29','2026-09-30','2026-10-22'):
    r = con.execute("SELECT COUNT(*) n, SUM(substr(symbol,1,3)='000') z FROM daily_bar WHERE trade_date=?", (d,)).fetchone()
    print(d, "total=", r["n"], "000段=", r["z"])
print("\n=== 全库 source 分布 ===")
for r in con.execute("SELECT source, COUNT(*) n, MIN(trade_date) a, MAX(trade_date) b FROM daily_bar GROUP BY source"):
    print(dict(r))
print("\n=== 2026-09-29 最近完整日的 symbol 前缀分布 ===")
import collections
c = collections.Counter(r["symbol"][:3] for r in con.execute("SELECT symbol FROM daily_bar WHERE trade_date='2026-09-29'"))
print(dict(sorted(c.items(), key=lambda kv:-kv[1])[:12]))
