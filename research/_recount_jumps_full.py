# -*- coding: utf-8 -*-
"""全库复核：v1 的 |日收益|>21% 到底有多少行、分布在哪（只读）。

用 SQL 窗口函数 LAG(PARTITION BY symbol ORDER BY trade_date) —— 从根上避免
"pct_change 在乱序行上算相邻差"那个会把结果放大成假跳变的坑
（2026-10-23 我自己的校验脚本就踩过一次：漏 ORDER BY 报出 39 条，实际 0 条）。

目的：核对审计 A 的 P0-2 量化（"|日收益|>21% 的 1,326 行中 68% 在源切换点"）。
"""
import sqlite3
import sys

DB = r"E:\aiq-portable\data\aiq.db"
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)

BASE = """
WITH r AS (
  SELECT symbol, trade_date, close, source,
         LAG(close) OVER (PARTITION BY symbol ORDER BY trade_date) AS prev,
         LAG(source) OVER (PARTITION BY symbol ORDER BY trade_date) AS prev_src
  FROM daily_bar WHERE data_version='v1'
)
SELECT * FROM r WHERE prev>0 AND prev IS NOT NULL
  AND ABS(close/prev - 1) > {th}
"""

for th in (0.21, 0.50):
    n = con.execute(f"SELECT COUNT(*) FROM ({BASE.format(th=th)})").fetchone()[0]
    tot = con.execute("SELECT COUNT(*) FROM daily_bar WHERE data_version='v1'").fetchone()[0]
    print(f"|日收益|>{th:.0%}:  {n:,} 行 / {tot:,} 行 = {n/tot*100:.4f}%")

print("\n== |日收益|>21% 的行，按『当日 source 与前一交易日 source 是否相同』分类")
q = BASE.format(th=0.21)
rows = con.execute(f"""
  SELECT CASE WHEN source = prev_src THEN '同日源(未切换)' ELSE '跨源切换点' END AS kind,
         COUNT(*) n
  FROM ({q}) GROUP BY kind
""").fetchall()
tot = sum(r[1] for r in rows) or 1
for k, n in rows:
    print(f"  {k:16s} {n:5d}  ({n/tot:.0%})")

print("\n== 按年月分布（前 15）")
for ym, n in con.execute(f"""
  SELECT substr(trade_date,1,7) ym, COUNT(*) n FROM ({q})
  GROUP BY ym ORDER BY n DESC LIMIT 15
"""):
    print(f"  {ym}  {n}")

print("\n== 2026-08 源切换前后（切换发生在 2026-08-07 附近的 eastmoney→sina）")
for lo, hi, label in (("2026-06-01", "2026-08-06", "切换前"),
                      ("2026-08-07", "2026-10-22", "切换后")):
    n = con.execute(f"""
      SELECT COUNT(*) FROM ({q}) WHERE trade_date>=? AND trade_date<=?
    """, (lo, hi)).fetchone()[0]
    m = con.execute("""SELECT COUNT(*) FROM daily_bar WHERE data_version='v1'
                       AND trade_date>=? AND trade_date<=?""", (lo, hi)).fetchone()[0]
    print(f"  {label}（{lo}~{hi}）: {n} 行 / {m:,} 行 = {n/max(m,1)*100:.4f}%")
con.close()
