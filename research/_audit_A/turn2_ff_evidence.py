# -*- coding: utf-8 -*-
"""资金流口径取证 + 新浪源可用性实测。

1) 定量：super_large_net / turnover_rate 覆盖率的按日跳变（口径切换点）
2) 定量：断供起点
3) 实测：新浪 ssl_qsfx_lscjfb 当前是否可用、单只耗时、返回字段
"""
from __future__ import annotations

import json
import sqlite3
import time

import requests

DB = "E:/aiq-portable/data/aiq.db"
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=30)
con.row_factory = sqlite3.Row
c = con.cursor()


def q(sql, p=()):
    return [dict(r) for r in c.execute(sql, p).fetchall()]


out = {}
# 1) 按日覆盖率（2026-08-25 起），看 09-11/09-14 的跳变
out["daily"] = q(
    "SELECT trade_date, COUNT(*) n, "
    "ROUND(1.0*SUM(super_large_net IS NOT NULL)/COUNT(*),3) sl_cov, "
    "ROUND(1.0*SUM(turnover_rate IS NOT NULL)/COUNT(*),3) tr_cov, "
    "ROUND(1.0*SUM(amount IS NOT NULL)/COUNT(*),3) amt_cov, "
    "ROUND(AVG(ABS(main_net))) abs_main "
    "FROM fund_flow_daily WHERE trade_date>='2026-08-25' GROUP BY trade_date "
    "ORDER BY trade_date")
# 2) 口径切换前后各 8 个交易日的分位数对比（只看 main_net 的量级）
out["before_after"] = q(
    "SELECT CASE WHEN trade_date<'2026-09-14' THEN 'before(<09-14)' ELSE 'after(>=09-14)' END seg, "
    "COUNT(*) n, COUNT(DISTINCT trade_date) nd, "
    "ROUND(AVG(ABS(main_net))) avg_abs, ROUND(AVG(main_net)) avg_signed, "
    "ROUND(AVG(ABS(super_large_net))) avg_abs_sl, ROUND(AVG(ABS(amount))) avg_abs_amt "
    "FROM fund_flow_daily WHERE trade_date BETWEEN '2026-08-28' AND '2026-09-29' GROUP BY seg")
# 3) 断供起点 + 与日线交易日对比
out["coverage_vs_bars"] = q(
    "SELECT b.trade_date, COUNT(f.symbol) n_ff "
    "FROM (SELECT DISTINCT trade_date FROM daily_bar WHERE trade_date>='2026-09-20') b "
    "LEFT JOIN (SELECT DISTINCT trade_date, symbol FROM fund_flow_daily) f "
    "ON f.trade_date=b.trade_date GROUP BY b.trade_date ORDER BY b.trade_date")
# 4) 全表口径分布（按年）
out["by_year"] = q(
    "SELECT substr(trade_date,1,4) y, COUNT(*) n, "
    "ROUND(1.0*SUM(super_large_net IS NOT NULL)/COUNT(*),3) sl_cov FROM fund_flow_daily "
    "GROUP BY y ORDER BY y")
con.close()

# 5) 新浪源实测
URL = ("https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
       "MoneyFlow.ssl_qsfx_lscjfb")
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
           "Referer": "https://finance.sina.com.cn"}
sess = requests.Session()
probe = {}
for sym, code in (("600519", "sh600519"), ("000001", "sz000001"), ("920000", "bj920000")):
    t0 = time.perf_counter()
    try:
        r = sess.get(URL, params={"page": 1, "num": 60, "sort": "opendate", "asc": "0",
                                  "daima": code}, headers=HEADERS, timeout=20)
        dt = time.perf_counter() - t0
        ok = r.status_code == 200 and r.text.startswith("[")
        rows = json.loads(r.text) if ok else []
        probe[sym] = {
            "status": r.status_code, "ok": ok, "sec": round(dt, 2),
            "rows": len(rows), "newest": rows[0].get("opendate") if rows else None,
            "fields": sorted(rows[0].keys()) if rows else None,
        }
        if rows:
            r0 = float(rows[0].get("r0_net") or 0)
            r1 = float(rows[0].get("r1_net") or 0)
            probe[sym]["newest_r0_plus_r1"] = r0 + r1
            probe[sym]["newest_netamount"] = rows[0].get("netamount")
    except Exception as e:  # noqa: BLE001
        probe[sym] = {"error": f"{type(e).__name__}: {str(e)[:100]}"}
out["sina_probe"] = probe

print(json.dumps(out, ensure_ascii=False, default=str, indent=1))
