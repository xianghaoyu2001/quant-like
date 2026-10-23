# -*- coding: utf-8 -*-
"""看 FN 那几天库内到底是什么行（是否缺行 / volume>0 / open!=close）。"""
import sqlite3

c = sqlite3.connect("file:E:/aiq-portable/data/aiq.db?mode=ro", uri=True)
c.row_factory = sqlite3.Row
for sym, days in (("002731", ["2026-09-01", "2026-09-02", "2026-09-04", "2026-09-07", "2026-09-08", "2026-09-30"]),
                  ("000670", ["2022-10-31", "2022-11-01", "2022-11-02", "2022-11-03"]),
                  ("600530", ["2026-07-31", "2026-08-03", "2026-08-04"])):
    print(f"--- {sym} ---")
    for d in days:
        r = c.execute("SELECT symbol, trade_date, open, high, low, close, volume, amount, "
                      "suspended, source FROM daily_bar WHERE symbol=? AND trade_date=?",
                      (sym, d)).fetchone()
        print("  ", d, dict(r) if r else "缺行（daily_bar 无该日）")
c.close()
