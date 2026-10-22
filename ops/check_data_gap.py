# -*- coding: utf-8 -*-
"""数据完整性检查（Guard2 每分钟调用）：
最新交易日日线 < 4000 只 → 输出 GAP（Guard2 据此 spawn fetch 自愈）+ 告警每日去重。
边界说明：盘中当日日线本就无行，MAX(trade_date) 恒为上一交易日——
上一交易日残缺（如 fetch 限流中断）才是真缺口。"""
import sqlite3
import sys

c = sqlite3.connect(r"E:\aiq-portable\data\aiq.db")
# P（2026-08-25 边界修复）：排除"今天"——盘中当日日线本就无行（盘后入库），
# 不排除会把每个盘中分钟都误判为缺口。检查对象 = 上一交易日。
r = c.execute("SELECT trade_date, COUNT(*) FROM daily_bar "
              "WHERE trade_date=(SELECT MAX(trade_date) FROM daily_bar "
              "WHERE trade_date < date('now','localtime'))").fetchone()
td, n = r[0], r[1]
if n >= 4000:
    print(f"OK {td} {n}")
    c.close()
    sys.exit(0)

print(f"GAP {td} {n}")
# 告警每日去重（同 kind 每天一条）
dup = c.execute("SELECT id FROM alert_log WHERE kind='data_gap' AND ts>=?",
                (td + "T00:00:00",)).fetchone()
if not dup:
    c.execute("INSERT INTO alert_log(ts,kind,symbol,title,text,status) "
              "VALUES(datetime('now','localtime'),'data_gap','-','日线数据缺口',"
              f"('最新交易日 {td} 仅 {n} 只（应≥4000）——数据源故障，Guard2 已自动触发 fetch 自愈'),'open')")
    c.commit()
    print("ALERT_NEW")
c.close()
