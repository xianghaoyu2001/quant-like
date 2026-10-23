import sqlite3
con = sqlite3.connect(r"file:E:\aiq-portable\data\aiq.db?mode=ro", uri=True)
con.row_factory = sqlite3.Row
print("=== 所有含 profile 的表 ===")
tabs = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
for t in tabs:
    cols = [r[1] for r in con.execute(f"PRAGMA table_info({t})")]
    if "profile" in cols:
        n = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        print(f"{t:28s} rows={n:8d} cols={cols}")
print("\n=== paper_* 全部表（含归档）===")
for t in tabs:
    if t.startswith("paper_"):
        sql = con.execute("SELECT sql FROM sqlite_master WHERE name=?", (t,)).fetchone()
        n = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        print(f"--- {t} rows={n}\n{(sql['sql'] or '')[:400]}\n")
print("=== model_registry 结构 ===")
print(con.execute("SELECT sql FROM sqlite_master WHERE name='model_registry'").fetchone()["sql"])
print("\n=== cycle_log 结构 ===")
print(con.execute("SELECT sql FROM sqlite_master WHERE name='cycle_log'").fetchone()["sql"])
con.close()
