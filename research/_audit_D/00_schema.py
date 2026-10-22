# -*- coding: utf-8 -*-
"""D 审计：生产库只读结构探查。"""
import sqlite3
import sys

DB = "file:E:/aiq-portable/data/aiq.db?mode=ro"

def conn():
    c = sqlite3.connect(DB, uri=True, timeout=30)
    c.row_factory = sqlite3.Row
    return c

def main():
    c = conn()
    tabs = [r["name"] for r in c.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    print("TABLES(%d): %s" % (len(tabs), tabs))
    for t in ("signal", "recommendation", "cycle_log", "paper_account",
              "paper_position", "paper_equity", "paper_trade", "backtest_run",
              "backtest_trade", "replay_run", "model_registry", "app_state"):
        if t not in tabs:
            print("\n-- %s MISSING" % t)
            continue
        cols = [(r["name"], r["type"]) for r in c.execute("PRAGMA table_info(%s)" % t)]
        n = c.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]
        print("\n-- %s  rows=%d" % (t, n))
        print("   cols:", cols)
    c.close()

if __name__ == "__main__":
    main()
