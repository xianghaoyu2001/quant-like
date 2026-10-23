# -*- coding: utf-8 -*-
"""task-11 探查七：单只标的的 v1 来源序列（判断是"按日交替"还是"成块切换"）。"""
import sqlite3

con = sqlite3.connect("file:E:/aiq-portable/data/aiq.db?mode=ro", uri=True)

for sym in ("600001", "000001", "301086"):
    rows = con.execute(
        "SELECT trade_date, source, close, open FROM daily_bar "
        "WHERE symbol=? AND data_version='v1' AND trade_date >= '2026-07-20' "
        "ORDER BY trade_date", (sym,)).fetchall()
    print(f"\n== {sym}  v1 近 {len(rows)} 行 ==")
    prev = None
    for d, src, c, o in rows:
        r = (c / prev[1] - 1.0) if prev and prev[1] else float("nan")
        flag = "  <-- 源切换" if prev and src != prev[0] else ""
        print(f"  {d} {src:<12} close={c:>10.4f} ret={r:>7.2%}{flag}")
        prev = (src, c)
con.close()
