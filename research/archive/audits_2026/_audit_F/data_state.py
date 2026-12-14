import sqlite3
con = sqlite3.connect(r"file:E:\aiq-portable\data\aiq.db?mode=ro", uri=True)
con.row_factory = sqlite3.Row
print("=== daily_bar 最近 12 个交易日行数 ===")
for r in con.execute("SELECT trade_date, COUNT(*) n, COUNT(DISTINCT symbol) s FROM daily_bar "
                     "GROUP BY trade_date ORDER BY trade_date DESC LIMIT 12"):
    print(f"{r['trade_date']} rows={r['n']:6d} symbols={r['s']:5d}")
print("\n=== 2026-10-21 的 264 行样本（哪来的？）===")
for r in con.execute("SELECT symbol, close, volume, source, data_version FROM daily_bar "
                     "WHERE trade_date='2026-10-21' LIMIT 5"):
    print(dict(r))
print("\n=== realtime_snapshot max ts ===")
print(dict(con.execute("SELECT MAX(ts) FROM realtime_snapshot").fetchone() and
           con.execute("SELECT ts, COUNT(*) n FROM realtime_snapshot GROUP BY ts ORDER BY ts DESC LIMIT 1").fetchone()))
print("\n=== 最近 5 天 daily_valuation ===")
for r in con.execute("SELECT trade_date, COUNT(*) n FROM daily_valuation GROUP BY trade_date ORDER BY trade_date DESC LIMIT 5"):
    print(dict(r))
