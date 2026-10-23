# -*- coding: utf-8 -*-
"""数据状态快照（报告用）：5 族的源表状态 + train 段/近端覆盖，带时间戳。

注意：审计期间数据层有并行回补（ps_ttm / fund_flow），本脚本只记录"某一时刻"。
"""
from __future__ import annotations

import sqlite3

import pandas as pd

DB = "E:/aiq-portable/data/aiq.db"
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
q = lambda s, p=(): pd.read_sql_query(s, con, params=p)

now = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
print(f"快照时间 {now}")
end = q("SELECT MAX(trade_date) d FROM daily_bar")["d"].iloc[0]
TRAIN_HI = "2025-08-18"
print(f"daily_bar 数据末日 = {end}；train_df 近似区间 = 2021-09-23 ~ {TRAIN_HI}")

print("\n== 源表状态 ==")
for t in ("fund_flow_daily", "limit_up_pool", "lhb_record", "commodity_daily"):
    r = q(f"SELECT COUNT(*) n, COUNT(DISTINCT trade_date) d, MIN(trade_date) mn, "
          f"MAX(trade_date) mx FROM {t}").to_dict("records")[0]
    print(f"  {t:16s} {r}")

print("\n== limit_up_pool 与 train 段的关系（决定 f_is_zt/f_zt_*）==")
print(q("""SELECT COUNT(*) n FROM limit_up_pool WHERE trade_date<=?""",
        (TRAIN_HI,)).to_dict("records"))
print("  近 60 交易日 limit_up 行数:",
      q("""SELECT COUNT(*) n FROM limit_up_pool WHERE trade_date>=
           (SELECT MAX(trade_date) FROM daily_bar) """).to_dict("records"))
print(q("""SELECT COUNT(*) n, COUNT(DISTINCT trade_date) d FROM limit_up_pool
           WHERE trade_date >= date((SELECT MAX(trade_date) FROM daily_bar), '-90 day')""")
      .to_dict("records"))

print("\n== fund_flow_daily 近 60 交易日 ==")
print(q("""SELECT COUNT(*) n, COUNT(main_net) mn, COUNT(super_large_net) sln,
                  COUNT(large_net) ln, SUM(CASE WHEN main_net=0 THEN 1 ELSE 0 END) zeros
           FROM fund_flow_daily
           WHERE trade_date >= date((SELECT MAX(trade_date) FROM daily_bar), '-90 day')""")
      .to_dict("records"))

print("\n== lhb_record 近 60 交易日 ==")
print(q("""SELECT COUNT(*) n, COUNT(net_buy) nb FROM lhb_record
           WHERE trade_date >= date((SELECT MAX(trade_date) FROM daily_bar), '-90 day')""")
      .to_dict("records"))

print("\n== daily_valuation.ps_ttm（审计期间被并行回补）==")
print(q("""SELECT COUNT(*) n, COUNT(ps_ttm) ps FROM daily_valuation""").to_dict("records"))
print(q("""SELECT COUNT(*) n, COUNT(ps_ttm) ps FROM daily_valuation
           WHERE trade_date BETWEEN '2021-09-23' AND ?""", (TRAIN_HI,)).to_dict("records"))
con.close()
