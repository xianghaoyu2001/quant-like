# -*- coding: utf-8 -*-
import sqlite3

c = sqlite3.connect("file:E:/aiq-portable/data/aiq.db?mode=ro", uri=True)
print("按日 rl_weight 非空：")
for r in c.execute(
        "SELECT substr(ts,1,10) d, COUNT(*) n, SUM(rl_weight IS NOT NULL) nn, "
        "MIN(rl_weight), MAX(rl_weight) FROM signal GROUP BY d ORDER BY d DESC LIMIT 10"):
    print("  ", r)
print("有 rl_weight 的周期数：",
      list(c.execute("SELECT COUNT(DISTINCT cycle_id) FROM signal WHERE rl_weight IS NOT NULL")))
print("signal 周期总数：", list(c.execute("SELECT COUNT(DISTINCT cycle_id) FROM signal")))
print("pushed_flag 分布：", list(c.execute(
    "SELECT pushed_flag, push_channel, COUNT(*) FROM recommendation GROUP BY 1,2")))
c.close()
