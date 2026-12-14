# -*- coding: utf-8 -*-
"""T4 探针 3：定位 4 次"行业超上限"事件的上下文，验证 max_industry_frac 语义。

同时统计：每个 cycle 的 buy 行业分布（用 instrument.industry 真实映射），
以及"若不加行业约束会买什么"的对照（top_k 里同行业占比）。
"""
import sqlite3
from collections import Counter, defaultdict

DB = r"E:\aiq-portable\data\aiq.db"


def main() -> int:
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    ind = {str(r["symbol"]).zfill(6): (r["industry"] or "?")
           for r in c.execute("SELECT symbol, industry FROM instrument")}
    print(f"industry map n={len(ind)}  非空行业 n={sum(1 for v in ind.values() if v != '?')}")
    cnt = Counter(ind.values())
    print("行业数:", len(cnt), "  每行业股票数中位:",
          sorted(cnt.values())[len(cnt) // 2] if cnt else 0)

    print("\n=== 触发 '超上限' 的 signal 行 ===")
    rows = list(c.execute(
        "SELECT ts, profile, cycle_id, symbol, action, final_score, reasons "
        "FROM signal WHERE reasons LIKE '%超上限%' ORDER BY ts"))
    for r in rows:
        print(f"  {r['ts'][:19]} [{r['profile']}] {r['symbol']} {ind.get(r['symbol'],'?')}"
              f" act={r['action']} score={r['final_score']:.3f}")
        print(f"      {r['reasons'][:180]}")

    print("\n=== 触发 '行业分散' 的 signal 行（按轨计数）===")
    for r in c.execute(
            "SELECT profile, COUNT(*) n FROM signal WHERE reasons LIKE '%行业分散%' "
            "GROUP BY profile"):
        print(f"  {r['profile']}: {r['n']}")

    print("\n=== 每个 cycle 的 buy 行行业分布（有 buy 的 cycle）===")
    recs = list(c.execute(
        "SELECT cycle_id, ts, profile, symbol FROM recommendation "
        "WHERE action='buy' ORDER BY ts"))
    per = defaultdict(list)
    for r in recs:
        per[(r["profile"], r["cycle_id"], r["ts"][:16])].append(str(r["symbol"]).zfill(6))
    n_dup = 0
    for key, syms in sorted(per.items())[-20:]:
        inds = [ind.get(s, "?") for s in syms]
        c2 = Counter(inds)
        top = c2.most_common(1)[0] if c2 else ("-", 0)
        flag = " <== 同行业多只" if top[1] > 1 else ""
        if top[1] > 1:
            n_dup += 1
        print(f"  {key[2]} [{key[0]:4s}] k={len(syms)} top_ind={top[0]}({top[1]}) "
              f"inds={dict(c2)}{flag}")
    print(f"\n  近 20 个有 buy 的 cycle 里，同行业多只买入: {n_dup}")

    print("\n=== 全窗口：同 cycle 同行业 buy>1 的比例 ===")
    total = len(per)
    dup_cycles = 0
    for key, syms in per.items():
        c2 = Counter(ind.get(s, "?") for s in syms)
        if any(v > 1 for v in c2.values()):
            dup_cycles += 1
    print(f"  {dup_cycles}/{total} = {dup_cycles/max(total,1):.0%}")

    print("\n=== 每轨 buy 的行业熵（分散度，越高越分散）===")
    import math
    for pf in ("star", "main"):
        allb = [ind.get(str(r["symbol"]).zfill(6), "?") for r in recs if r["profile"] == pf]
        c2 = Counter(allb)
        n = sum(c2.values())
        ent = -sum((v / n) * math.log(v / n) for v in c2.values()) if n else 0
        print(f"  {pf}: n_buy={n} n_industry={len(c2)} entropy={ent:.2f} "
              f"({ent/math.log(max(len(c2),2)):.0%} of max)  top5={c2.most_common(5)}")
    c.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
