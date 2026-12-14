# -*- coding: utf-8 -*-
"""审计用：估值覆盖机制拆解（只读）。"""
import sqlite3

import pandas as pd

con = sqlite3.connect("file:E:/aiq-portable/data/aiq.db?mode=ro", uri=True)
q = lambda s: pd.read_sql_query(s, con)

print("== 近 15 个交易日 daily_valuation 覆盖 ==")
print(q("""SELECT trade_date, COUNT(*) n,
   SUM(CASE WHEN pe_ttm IS NOT NULL THEN 1 ELSE 0 END) pe,
   SUM(CASE WHEN pb_mrq IS NOT NULL THEN 1 ELSE 0 END) pb,
   SUM(CASE WHEN market_cap IS NOT NULL THEN 1 ELSE 0 END) cap
FROM daily_valuation WHERE trade_date>='2026-09-10'
GROUP BY trade_date ORDER BY trade_date DESC""").to_string(index=False))

print("\n== 近 365 天 pe_ttm 逐日覆盖率分布（仅交易日）==")
d = q("""SELECT v.trade_date, COUNT(*) n,
   SUM(CASE WHEN v.pe_ttm IS NOT NULL THEN 1 ELSE 0 END) pe
FROM daily_valuation v
WHERE v.trade_date >= date((SELECT MAX(trade_date) FROM daily_valuation),'-365 day')
GROUP BY v.trade_date""")
d["c"] = d["pe"] / d["n"]
print(f"日期数 {len(d)}  pe 覆盖: p10={d['c'].quantile(.1):.3f} "
      f"p50={d['c'].median():.3f} p90={d['c'].quantile(.9):.3f} "
      f"min={d['c'].min():.3f} max={d['c'].max():.3f}")

print("\n== 最近一次 pe_ttm 观测距今天数（按股票）==")
print(q("""WITH last AS (SELECT symbol, MAX(trade_date) d FROM daily_valuation
                     WHERE pe_ttm IS NOT NULL GROUP BY symbol),
                mx AS (SELECT MAX(trade_date) m FROM daily_valuation)
SELECT
  SUM(CASE WHEN julianday((SELECT m FROM mx)) - julianday(d) <= 10 THEN 1 ELSE 0 END) AS 十日内,
  SUM(CASE WHEN julianday((SELECT m FROM mx)) - julianday(d) >  10 THEN 1 ELSE 0 END) AS 超十日,
  SUM(CASE WHEN julianday((SELECT m FROM mx)) - julianday(d) >  30 THEN 1 ELSE 0 END) AS 超三十日,
  COUNT(*) 总股票数 FROM last""").to_string(index=False))

print("\n== 最近 6 个交易日 有 pe 观测的股票并集 ==")
print(q("""SELECT COUNT(DISTINCT symbol) 有pe股票 FROM daily_valuation
           WHERE trade_date >= '2026-09-19' AND pe_ttm IS NOT NULL""").to_string(index=False))
print(q("""SELECT COUNT(DISTINCT symbol) 有pb股票 FROM daily_valuation
           WHERE trade_date >= '2026-09-19' AND pb_mrq IS NOT NULL""").to_string(index=False))

print("\n== 全历史（2021-07 起）曾出现过 pe_ttm 的股票数 ==")
print(q("""SELECT COUNT(DISTINCT symbol) n FROM daily_valuation
           WHERE pe_ttm IS NOT NULL""").to_string(index=False))

print("\n== 情绪三表 ==")
for t in ("fund_flow_daily", "limit_up_pool", "lhb_record"):
    print(" ", t, q(f"SELECT COUNT(*) n, COUNT(DISTINCT trade_date) d, "
                    f"MIN(trade_date) mn, MAX(trade_date) mx FROM {t}").to_dict("records"))

print("\n== daily_bar source ==")
print(q("SELECT source, COUNT(*) n FROM daily_bar GROUP BY source").to_string(index=False))
print("\n== 000300 ==")
print(q("""SELECT COUNT(*) n, MIN(trade_date) mn, MAX(trade_date) mx,
                  data_version dv FROM daily_bar WHERE symbol='000300'""").to_string(index=False))
print("\n== industry 为空 ==")
print(q("""SELECT COUNT(*) n FROM instrument
           WHERE industry IS NULL OR industry=''""").to_string(index=False))
print("\n== 北交所(920/8xx) 是否在 universe.boards ==")
print(q("""SELECT substr(symbol,1,3) b, COUNT(*) n FROM instrument
           WHERE status='active' AND substr(symbol,1,3) IN ('920','830','430','870','871')
           GROUP BY b""").to_string(index=False))
con.close()
