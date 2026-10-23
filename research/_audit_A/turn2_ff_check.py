# -*- coding: utf-8 -*-
"""验证资金流回填：口径是否统一 + turnover/amount 是否被保留。"""
import sqlite3

c = sqlite3.connect("file:E:/aiq-portable/data/aiq.db?mode=ro", uri=True)
c.row_factory = sqlite3.Row
print("== 前 3 只（000001/000002/000004）在 2026-09-10~10-22 的行 ==")
for r in c.execute(
        "SELECT trade_date, symbol, ROUND(main_net) mn, ROUND(super_large_net) sl, "
        "ROUND(large_net) lg, ROUND(turnover_rate,3) tr, ROUND(amount) amt "
        "FROM fund_flow_daily WHERE symbol IN ('000001','000002','000004') "
        "AND trade_date>='2026-09-10' ORDER BY symbol, trade_date"):
    print("  ", dict(r))
print("\n== 全库：09-14 之后 sl 覆盖率（回填前为 0）==")
for r in c.execute(
        "SELECT CASE WHEN trade_date<'2026-09-14' THEN 'before' ELSE 'after' END seg, "
        "COUNT(*) n, SUM(super_large_net IS NOT NULL) sl, "
        "SUM(turnover_rate IS NOT NULL) tr, MAX(trade_date) mx "
        "FROM fund_flow_daily WHERE trade_date>='2026-09-01' GROUP BY seg"):
    print("  ", dict(r))
c.close()
