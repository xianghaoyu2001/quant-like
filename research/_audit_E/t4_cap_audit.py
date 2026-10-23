# -*- coding: utf-8 -*-
"""T4 探针 4：确认两个行业约束各自的真实触发次数与当时上下文。

- enforce_portfolio_caps 行业分支：reasons 含 "本次预估" + "超上限"
- enforce_topk_industry_cap：reasons 含 "行业分散"
另：统计原始 top-K 里"同行业>=3"的日数（= 现行 max_per=2 会真的降级/丢名额的日数）
"""
import sqlite3
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, r"E:\ai-quant")
DB = r"E:\aiq-portable\data\aiq.db"


def main() -> int:
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    ind = {str(r["symbol"]).zfill(6): (r["industry"] or "?")
           for r in c.execute("SELECT symbol, industry FROM instrument")}

    print("=== 1) enforce_portfolio_caps 行业分支触发（reasons 含 本次预估）===")
    rows = list(c.execute(
        "SELECT ts, profile, symbol, action, reasons FROM signal "
        "WHERE reasons LIKE '%本次预估%' ORDER BY ts"))
    print(f"  触发 {len(rows)} 次")
    for r in rows[:20]:
        print(f"   {r['ts'][:19]} [{r['profile']}] {r['symbol']} {ind.get(r['symbol'],'?')}"
              f" act={r['action']}  {r['reasons'][-90:]}")

    print("\n=== 2) enforce_topk_industry_cap 触发（reasons 含 行业分散）===")
    rows2 = list(c.execute(
        "SELECT ts, profile, cycle_id, symbol, reasons FROM signal "
        "WHERE reasons LIKE '%行业分散%' ORDER BY ts"))
    print(f"  触发 {len(rows2)} 次")
    for r in rows2[:25]:
        print(f"   {r['ts'][:19]} [{r['profile']}] {r['symbol']} {ind.get(r['symbol'],'?')}"
              f"  {r['reasons'][-70:]}")

    print("\n=== 3) 原始 top-K 同行业 >=3 的日数（现行 max_per=2 会丢名额）===")
    rows = list(c.execute(
        "SELECT profile, date, symbol, score FROM prediction "
        "WHERE profile IN ('star','main') AND score IS NOT NULL"))
    c.close()
    df = pd.DataFrame([dict(r) for r in rows])
    df["symbol"] = df["symbol"].astype(str).str.zfill(6)
    df["industry"] = df["symbol"].map(lambda s: ind.get(s, "?"))
    K = {"star": 4, "main": 5}
    for pf in ("star", "main"):
        sub = df[df["profile"] == pf]
        ge3 = 0
        n = 0
        dist = Counter()
        for d, g in sub.groupby("date"):
            g = g.sort_values("score", ascending=False).head(K[pf])
            if len(g) < K[pf]:
                continue
            n += 1
            cnt = Counter(g["industry"])
            mx = cnt.most_common(1)[0][1]
            dist[mx] += 1
            if mx >= 3:
                ge3 += 1
        print(f"  [{pf}] 可用日数={n}  原始 top-K 出现同行业>=3 的日数={ge3} "
              f"({ge3/max(n,1):.0%})  最大同行业只数分布={dict(sorted(dist.items()))}")
        # max_industry_frac=0.25 视角：1 只就占满 25%（star 25%/pos, main 12%）
        print(f"       position_frac={0.25 if pf=='star' else 0.12} → "
              f"25% 上限等效行业只数上限 ≈ {0.25/(0.25 if pf=='star' else 0.12):.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
