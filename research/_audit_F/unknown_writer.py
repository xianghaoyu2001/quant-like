import sqlite3, collections
con = sqlite3.connect(r"file:E:\aiq-portable\data\aiq.db?mode=ro", uri=True)
con.row_factory = sqlite3.Row
syms = [r["symbol"] for r in con.execute("SELECT symbol FROM daily_bar WHERE trade_date='2026-10-22' ORDER BY symbol")]
print("count:", len(syms), "first20:", syms[:20])
pre = collections.Counter(s[:3] for s in syms)
print("前缀分布:", dict(sorted(pre.items(), key=lambda kv:-kv[1])))
print("source 分布(10-22):", [dict(r) for r in con.execute(
    "SELECT source, COUNT(*) n FROM daily_bar WHERE trade_date='2026-10-22' GROUP BY source")])
print("\n=== 9-30 vs 10-22 的 symbol 是否同一批 ===")
a = {r["symbol"] for r in con.execute("SELECT symbol FROM daily_bar WHERE trade_date='2026-09-30'")}
b = set(syms)
print("9-30:", len(a), "10-22:", len(b), "交集:", len(a & b))
print("\n=== 这些 symbol 的 instrument 名称样本 ===")
q = ",".join("?"*20)
for r in con.execute(f"SELECT symbol,name,board FROM instrument WHERE symbol IN ({q})", syms[:20]):
    print(dict(r))
