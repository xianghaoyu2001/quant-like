# -*- coding: utf-8 -*-
"""决策层第一性原理检查：LLM 关闭时，final_score 的排序是否忠实于模型 ml_score？

如果两者排序不一致，说明决策层（combine/动量加成/池归一化）在系统性地扭曲模型输出——
而模型的预测力只存在于 ml_score 里。这是"模型很好但实盘选股不对"的常见根因。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.data.sqlite_store import SqliteStore

s = SqliteStore(Path(r"E:\aiq-portable\data\aiq.db"))
rows = s.query(
    "SELECT cycle_id, profile, symbol, ml_score, news_score, rl_weight, final_score, "
    "action, confidence FROM signal WHERE ts>='2026-10-23' AND ml_score IS NOT NULL")
df = pd.DataFrame(rows)
print(f"信号行数 {len(df):,}\n")
if df.empty:
    sys.exit(0)

print(f"{'cycle':10s}{'轨':6s}{'n':>6s}{'rank_corr':>11s}{'top8重合':>9s}"
      f"{'news非空':>9s}{'rl非空':>8s}  confidence 取值")
print("-" * 100)
for (cid, pf), g in df.groupby(["cycle_id", "profile"]):
    m = pd.to_numeric(g["ml_score"], errors="coerce")
    f = pd.to_numeric(g["final_score"], errors="coerce")
    ok = m.notna() & f.notna()
    if int(ok.sum()) < 10:
        continue
    sub = g[ok]
    mm = m[ok].to_numpy(dtype=float)
    ff = f[ok].to_numpy(dtype=float)
    syms = sub["symbol"].to_numpy()
    rho = float(pd.Series(mm).rank().corr(pd.Series(ff).rank()))
    k = 8
    kk = min(k, len(mm))
    top_m = set(syms[np.argsort(-mm)[:kk]])
    top_f = set(syms[np.argsort(-ff)[:kk]])
    n_news = int(pd.to_numeric(g["news_score"], errors="coerce").notna().sum())
    n_rl = int(pd.to_numeric(g["rl_weight"], errors="coerce").notna().sum())
    conf = sorted(pd.unique(pd.to_numeric(g["confidence"], errors="coerce").dropna()))
    print(f"{cid[-8:]:10s}{pf:6s}{int(ok.sum()):>6d}{rho:>11.4f}"
          f"{len(top_m & top_f):>7d}/{k:<2d}{n_news:>8d}{n_rl:>8d}  "
          f"{[round(float(c), 2) for c in conf[:6]]}")

print("\n== 解读")
print("  rank_corr ≈ 1 且 top8 全重合 → 决策层不改排序，模型的判断直达选股（好）")
print("  rank_corr 明显 < 1        → 决策层在扭曲模型输出（需查 combine/动量加成）")
print("  news非空=0                → LLM 关闭后 news 维度应为常数，不该影响排序")
