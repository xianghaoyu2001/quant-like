# -*- coding: utf-8 -*-
"""D 审计：reason 词表与漏斗标签探查。"""
import sqlite3
import re
from collections import Counter, defaultdict

DB = "file:E:/aiq-portable/data/aiq.db?mode=ro"

def conn():
    c = sqlite3.connect(DB, uri=True, timeout=60)
    c.row_factory = sqlite3.Row
    return c

def main():
    c = conn()
    cyc = c.execute("SELECT cycle_id, ts, n_recs, n_universe, status FROM cycle_log "
                    "ORDER BY ts").fetchall()
    print("cycles=%d  first=%s last=%s" % (len(cyc), cyc[0]["ts"], cyc[-1]["ts"]))
    ids = [r["cycle_id"] for r in cyc]
    # 每个周期的 signal 行数
    q = ("SELECT cycle_id, COUNT(*) n, SUM(action='buy') nb, SUM(action='sell') ns "
         "FROM signal WHERE cycle_id IN (%s) GROUP BY cycle_id" % ",".join("?"*len(ids)))
    print("\n-- 周期行数分布 --")
    rows = c.execute(q, ids).fetchall()
    print("cycles with signal rows: %d / %d" % (len(rows), len(ids)))

    # 只取最近的若干周期做词表
    last = ids[-6:]
    print("\n-- 最近 6 个周期 %s --" % last)
    pat = defaultdict(int)
    tokens = Counter()
    for cid in last:
        rs = c.execute("SELECT action, reasons FROM signal WHERE cycle_id=?", (cid,)).fetchall()
        for r in rs:
            t = r["reasons"] or ""
            for seg in t.split("；"):
                seg = seg.strip()
                if not seg:
                    continue
                key = re.split(r"[：:（(]", seg)[0][:24]
                tokens[key] += 1
                if r["action"] != r["action"]:
                    pass
                pat[(r["action"], key)] += 1
    print("%-30s %-10s %s" % ("reason-prefix", "action", "count"))
    for (act, k), n in sorted(pat.items(), key=lambda x: -x[1])[:60]:
        print("%-30s %-10s %d" % (k, act, n))
    c.close()

if __name__ == "__main__":
    main()
