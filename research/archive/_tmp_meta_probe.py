import sqlite3

DB = "file:E:/aiq-portable/data/aiq.db?mode=ro"
con = sqlite3.connect(DB, uri=True)
con.row_factory = sqlite3.Row

print("== prediction by model_version ==")
for r in con.execute(
        "SELECT model_version, COUNT(*) n, COUNT(DISTINCT date) nd, "
        "MIN(date) d0, MAX(date) d1 FROM prediction GROUP BY model_version "
        "ORDER BY n DESC LIMIT 15"):
    print(dict(r))

print("\n== rows per date (top version) ==")
top = con.execute(
    "SELECT model_version FROM prediction GROUP BY model_version "
    "ORDER BY COUNT(*) DESC LIMIT 1").fetchone()[0]
for r in con.execute(
        "SELECT date, COUNT(*) n FROM prediction WHERE model_version=? "
        "GROUP BY date ORDER BY date LIMIT 5", (top,)):
    print(dict(r), end=" ")
print()
for r in con.execute(
        "SELECT date, COUNT(*) n FROM prediction WHERE model_version=? "
        "GROUP BY date ORDER BY date DESC LIMIT 5", (top,)):
    print(dict(r), end=" ")
print("\nversion:", top)

print("\n== score distribution ==")
for r in con.execute(
        "SELECT MIN(score) a, AVG(score) b, MAX(score) c, "
        "AVG(prob_buy) pb, MIN(prob_buy) pb0, MAX(prob_buy) pb1 FROM prediction "
        "WHERE model_version=?", (top,)):
    print(dict(r))

print("\n== daily_bar coverage ==")
for r in con.execute(
        "SELECT COUNT(*) n, COUNT(DISTINCT date) nd FROM prediction WHERE model_version=?",
        (top,)):
    print(dict(r))
print(con.execute("SELECT MAX(trade_date), COUNT(*) FROM daily_bar").fetchone()[:])
print(con.execute("SELECT MIN(trade_date) FROM daily_bar").fetchone()[:])
print("\n== instrument industry coverage ==")
print(con.execute("SELECT COUNT(*), SUM(industry IS NOT NULL AND industry!='') "
                  "FROM instrument").fetchone()[:])
print("\n== daily_valuation columns ==")
print([r[1] for r in con.execute("PRAGMA table_info(daily_valuation)")])
con.close()
