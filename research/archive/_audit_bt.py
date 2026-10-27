# -*- coding: utf-8 -*-
"""Backtest run history + prediction IC by model version + paper equity."""
import sqlite3, sys, json
db = sys.argv[1] if len(sys.argv) > 1 else r"E:\aiq-portable\data\aiq.db"
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
con.text_factory = lambda b: b.decode("utf-8", "replace")
cur = con.cursor()

def cols(t):
    return [r[1] for r in cur.execute(f'PRAGMA table_info("{t}")')]

print("== backtest_run cols:", cols("backtest_run"))
print("\n== all backtest runs (newest 30)")
for r in cur.execute("""SELECT rowid, model_version, start, end, status, metrics_json
                        FROM backtest_run ORDER BY rowid DESC LIMIT 30"""):
    m = {}
    try:
        m = json.loads(r[5] or "{}")
    except Exception:
        m = {"raw": str(r[5])[:200]}
    keys = ("total_return", "annual_return", "sharpe", "max_drawdown", "win_rate",
            "n_trades", "excess_return", "benchmark_return", "calmar")
    show = {k: m.get(k) for k in keys if k in m}
    if not show:
        show = {k: m[k] for k in list(m)[:10]}
    print(f"  #{r[0]} {r[1]} {r[2]}~{r[3]} [{r[4]}]")
    print(f"      {show}")

print("\n== paper_equity head/tail")
rows = list(cur.execute("SELECT ts, equity, cash, market_value FROM paper_equity ORDER BY ts"))
if rows:
    print("  first:", rows[0])
    print("  last :", rows[-1])
    print("  n =", len(rows))

print("\n== paper_account")
for r in cur.execute("SELECT * FROM paper_account"):
    print("  ", r)

print("\n== prediction: dates per model_version")
for r in cur.execute("""SELECT model_version, COUNT(DISTINCT date) d, MIN(date), MAX(date), COUNT(*)
                        FROM prediction GROUP BY model_version ORDER BY MAX(date) DESC LIMIT 12"""):
    print(f"  {r[0]:34s} days={r[1]:4d} {r[2]}..{r[3]} rows={r[4]}")

print("\n== recent 20 backtest_trade aggregate by run? (backtest_trade has no run id) sample:")
for r in cur.execute("SELECT * FROM backtest_trade LIMIT 3"):
    print("  ", r)
con.close()
