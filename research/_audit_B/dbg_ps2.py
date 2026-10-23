# -*- coding: utf-8 -*-
"""ps_ttm 现状复测（数据层在审计期间被回补，需重新取证）。"""
import sqlite3

import pandas as pd

con = sqlite3.connect("file:E:/aiq-portable/data/aiq.db?mode=ro", uri=True)
q = lambda s, p=(): pd.read_sql_query(s, con, params=p)

print("== ps_ttm 按月分布（近 20 个月） ==")
print(q("""SELECT substr(trade_date,1,7) m, COUNT(*) n, COUNT(ps_ttm) ps
           FROM daily_valuation WHERE trade_date>='2025-01-01'
           GROUP BY m ORDER BY m DESC LIMIT 22""").to_string(index=False))

TRAIN_LO, TRAIN_HI = "2021-09-23", "2025-08-18"     # 5 年窗口前 80% 减 purge
print(f"\n== train 段 [{TRAIN_LO} ~ {TRAIN_HI}] ==")
r = q("""SELECT COUNT(*) n, COUNT(ps_ttm) ps FROM daily_valuation
         WHERE trade_date>=? AND trade_date<=?""", (TRAIN_LO, TRAIN_HI))
print(r.to_dict("records"))
print(q("""SELECT substr(trade_date,1,7) m, COUNT(*) n, COUNT(ps_ttm) ps
           FROM daily_valuation WHERE trade_date>=? AND trade_date<=?
           GROUP BY m ORDER BY m LIMIT 5""", (TRAIN_LO, TRAIN_HI)).to_string(index=False))

print("\n== 近 120 自然日 ==")
print(q("""SELECT COUNT(*) n, COUNT(ps_ttm) ps, MIN(trade_date) mn, MAX(trade_date) mx
           FROM daily_valuation WHERE trade_date>='2026-06-24'""").to_dict("records"))

print("\n== daily_valuation 全表 ==")
print(q("""SELECT COUNT(*) n, COUNT(pe_ttm) pe, COUNT(pb_mrq) pb, COUNT(ps_ttm) ps,
                  MIN(trade_date) mn, MAX(trade_date) mx FROM daily_valuation""")
      .to_dict("records"))
con.close()
