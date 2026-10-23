import sqlite3
con = sqlite3.connect(r"file:E:\aiq-portable\data\aiq.db?mode=ro", uri=True)
for t in ("paper_account","paper_position","paper_trade","paper_equity"):
    print(t, con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
print("accounts:")
for r in con.execute("SELECT id,name,cash,total_asset,profile FROM paper_account"):
    print("  ", r)
con.close()
