# -*- coding: utf-8 -*-
"""观察生产库 suspended 变化 + 抽查 5 只已知停牌股。"""
import sqlite3
import sys

c = sqlite3.connect("file:E:/aiq-portable/data/aiq.db?mode=ro", uri=True)
c.row_factory = sqlite3.Row
print("suspended 分布：", [dict(r) for r in c.execute(
    "SELECT suspended, COUNT(*) n FROM daily_bar GROUP BY suspended")])
print("备份表：", [r[0] for r in c.execute(
    "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'daily_bar_bak_%'")])
for t in [r[0] for r in c.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'daily_bar_bak_%'")]:
    print(f"  {t}: ", c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0], "行")
print("\n抽查 5 只已知停牌股（baostock tradestatus 已确认的停牌日）：")
CHECKS = [
    ("000670", ["2021-07-02", "2023-01-03", "2026-01-19"]),   # 长停牌后复牌
    ("002656", ["2023-05-04", "2025-06-03", "2026-07-17"]),
    ("600289", ["2021-12-27", "2024-01-02", "2025-07-08"]),
    ("688121", ["2026-05-06", "2026-06-03", "2026-07-06"]),
    ("002731", ["2026-09-30", "2026-10-22"]),
]
for sym, days in CHECKS:
    for d in days:
        r = c.execute("SELECT symbol, trade_date, volume, open, close, suspended, source "
                      "FROM daily_bar WHERE symbol=? AND trade_date=?", (sym, d)).fetchone()
        print("  ", dict(r) if r else f"{sym} {d} 缺行")
# 反向抽查：3 只从未停牌的蓝筹，不得出现 suspended=1
print("\n反向抽查（从未停牌，应全为 0）：")
for sym in ("600519", "000001", "300750"):
    n = c.execute("SELECT COUNT(*) FROM daily_bar WHERE symbol=? AND suspended=1", (sym,)).fetchone()[0]
    tot = c.execute("SELECT COUNT(*) FROM daily_bar WHERE symbol=?", (sym,)).fetchone()[0]
    print(f"   {sym}: suspended=1 → {n} / {tot} 行")
c.close()
