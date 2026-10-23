import sqlite3
con = sqlite3.connect(r"file:E:\aiq-portable\data\aiq.db?mode=ro", uri=True)
for r in con.execute("SELECT * FROM app_state"): print(r)
con.close()
