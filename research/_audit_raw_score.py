# -*- coding: utf-8 -*-
"""真正的选择分在哪：raw_score 与 ml_score 的关系（决策链是否忠实于模型）。

上一版误判说明：signal.final_score 被写成"选中标记"（未选中=0.0，选中者按名次
0.2/0.4/.../1.0），所以它与 ml_score 的 Spearman 必然接近 0——**不能**用它判断
决策链是否忠实。候选池里真正承载连续分数的是 raw_score。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore

cfg = load_config()
s = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
cid = s.query_one("SELECT cycle_id FROM cycle_log ORDER BY rowid DESC LIMIT 1")["cycle_id"]
print(f"周期 {cid}\n")

for pf in ("main", "star"):
    rows = s.query(
        "SELECT symbol, ml_score, raw_score, final_score, action, is_candidate "
        "FROM signal WHERE cycle_id=? AND profile=? AND ml_score IS NOT NULL",
        (cid, pf))
    if not rows:
        continue
    d = pd.DataFrame(rows)
    ml = pd.to_numeric(d["ml_score"], errors="coerce").to_numpy(float)
    raw = pd.to_numeric(d["raw_score"], errors="coerce").to_numpy(float)
    fin = pd.to_numeric(d["final_score"], errors="coerce").to_numpy(float)
    print(f"== 轨 {pf}  n={len(d):,}")
    print(f"   raw_score 唯一值 = {len(np.unique(np.round(raw[np.isfinite(raw)], 6)))}"
          f"   非空 = {int(np.isfinite(raw).sum())}")
    print(f"   final_score 唯一值 = {len(np.unique(np.round(fin[np.isfinite(fin)], 6)))}")
    # ml vs raw（连续对连续）
    ok = np.isfinite(ml) & np.isfinite(raw)
    if ok.sum() > 10:
        rho = pd.Series(ml[ok]).rank().corr(pd.Series(raw[ok]).rank())
        print(f"   Spearman(ml_score, raw_score) = {rho:+.4f}   n={int(ok.sum()):,}")
    # 买入的被选者：它们的 raw_score 是否就是最高的那几个？
    buys = d[d["action"] == "buy"]
    if len(buys):
        bq = pd.to_numeric(buys["raw_score"], errors="coerce")
        print(f"   买入 {len(buys)} 只: raw_score = "
              f"{[round(float(x), 4) for x in bq.head(8)]}")
        # 这些买入在 raw_score 全池里的名次
        allraw = pd.Series(raw[np.isfinite(raw)]).sort_values(ascending=False)
        bl = set(buys["symbol"])
        ranks = [int(np.where(np.isfinite(raw) &
                              (pd.Series(d["symbol"]).to_numpy() == sym))[0][0])
                 for sym in bl if (pd.Series(d["symbol"]) == sym).any()]
        # 直接按 raw 排序求名次
        order = pd.Series(raw).rank(ascending=False, method="min")
        rr = [int(order.iloc[i]) for i in np.where(d["symbol"].isin(bl).to_numpy())[0]]
        print(f"   它们在 raw_score 全池里的名次: {sorted(rr)}")
