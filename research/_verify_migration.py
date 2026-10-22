# -*- coding: utf-8 -*-
"""Post-migration verification (read-only)."""
import sqlite3

DB = r"E:\aiq-portable\data\aiq.db"
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
con.text_factory = lambda b: b.decode("utf-8", "replace")


def cols(t):
    return [r[1] for r in con.execute(f'PRAGMA table_info("{t}")')]


print("== profile 列存在性")
for t in ("signal", "recommendation", "prediction", "paper_account",
          "paper_position", "paper_trade", "paper_equity", "cycle_log",
          "model_registry", "backtest_run"):
    print(f"  {t:16s} profile={'profile' in cols(t)}")

print("\n== paper_equity 主键")
pk = [r[1] for r in con.execute('PRAGMA table_info("paper_equity")') if r[5]]
print("  PK =", pk)

print("\n== paper_account（双轨账户）")
for r in con.execute("SELECT id, profile, name, cash, market_value, total_asset "
                     "FROM paper_account ORDER BY id"):
    print("  ", r)

print("\n== paper_position（应为空，重置后）")
print("   count =", con.execute("SELECT COUNT(*) FROM paper_position").fetchone()[0])

print("\n== 归档表")
for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE '%archive%'"):
    n = con.execute(f'SELECT COUNT(*) FROM "{r[0]}"').fetchone()[0]
    print(f"   {r[0]:42s} {n}")

print("\n== 历史 profile 回填分布")
for t in ("signal", "recommendation", "prediction"):
    rows = con.execute(f"SELECT profile, COUNT(*) FROM {t} GROUP BY profile").fetchall()
    print(f"  {t:16s} {rows}")

print("\n== model_registry profile 分布")
print("  ", con.execute("SELECT profile, COUNT(*) FROM model_registry GROUP BY profile").fetchall())

print("\n== app_state")
for r in con.execute("SELECT k, v FROM app_state ORDER BY k"):
    print("  ", r)

print("\n== daily_bar 最新")
print("  ", con.execute("SELECT MAX(trade_date), COUNT(*) FROM daily_bar").fetchone())
print("  当日行数:", con.execute(
    "SELECT trade_date, COUNT(*) FROM daily_bar WHERE trade_date>='2026-10-20' "
    "GROUP BY trade_date").fetchall())
con.close()
