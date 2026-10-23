# -*- coding: utf-8 -*-
"""T4 探针 5：行业 beta 择时（"组合行业动量为负则降仓"）到底有没有用？

把决策日按"当日所选行业的 20 日动量（相对全市场中位）"分成两组，
比较两组里 top-K 的实际前向毛 alpha —— 若负组显著更差，降仓规则才有价值。
另外测一个"软倾斜"替代硬过滤。
"""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, r"E:\ai-quant")
from research._audit_E.t4_panel import (DB, K, POS, industry_momentum,  # noqa: E402
                                        load_data, fwd_returns, select)

H = 20


def main() -> int:
    pred, bars, ind = load_data()
    fwd = fwd_returns(bars, H)

    for profile in ("star", "main"):
        dates = sorted(pred[profile].keys())
        usable = [d for d in dates
                  if sum(1 for s in pred[profile][d] if d in fwd.get(s, {})) >= 30]
        ind_mom = industry_momentum(bars, ind, usable)
        k = K[profile]

        rec = []   # 每日：成分股所在行业中位动量 vs 全市场、以及当日 alpha
        for d in usable:
            score = pred[profile][d]
            sel = select(score, k, ind)
            rets = [fwd[s][d] for s in sel if d in fwd.get(s, {})]
            if len(rets) < k - 1:
                continue
            # 全市场中位（两轨）
            allr = [fwd[s][d] for pf in ("star", "main") for s in pred[pf][d]
                    if d in fwd.get(s, {})]
            if len(allr) < 30:
                continue
            mkt = float(np.median(allr))
            im = ind_mom.get(d, {})
            if not im:
                continue
            mkt_ind = float(np.median(list(im.values())))
            chosen = [im.get(ind.get(s, "?"), np.nan) for s in sel]
            chosen = [v for v in chosen if v == v]
            if not chosen:
                continue
            port_ind_mom = float(np.median(chosen))
            rec.append({
                "d": d,
                "port_ind_mom": port_ind_mom,
                "rel": port_ind_mom - mkt_ind,          # 组合行业动量相对市场
                "alpha": float(np.mean(rets)) - mkt,    # 当日 top-K 毛 alpha
            })
        df = pd.DataFrame(rec)
        print(f"\n===== {profile}: n_days={len(df)} =====")
        neg = df[df["rel"] < 0]
        pos = df[df["rel"] >= 0]
        for name, sub in (("组合行业动量<市场(负组)", neg), ("≥市场(正组)", pos)):
            if len(sub) < 3:
                print(f"  {name}: n={len(sub)} 样本不足")
                continue
            x = sub["alpha"]
            t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
            print(f"  {name:24s} n={len(x):2d} 毛alpha mean={x.mean():+.2%} "
                  f"t={t:+.2f} win={(x > 0).mean():.0%}")
        # 相关性：组合行业动量 vs 当日 alpha
        from scipy.stats import spearmanr
        rho, p = spearmanr(df["rel"], df["alpha"])
        print(f"  Spearman(组合行业动量相对, 当日alpha) = {rho:+.3f} (p={p:.2f})")
        # 规则收益：负组不买（持币） vs 一直买
        always = df["alpha"].mean()
        skip_neg = pos["alpha"].mean() if len(pos) else np.nan
        print(f"  规则对照：一直买 mean={always:+.2%} ；负组空仓 mean={skip_neg:+.2%} "
              f"（差 {skip_neg-always:+.2%}，但空仓天数 {len(neg)}/{len(df)}）")

        # 软倾斜：score 排名 + 0.2×行业动量排名（不剔除）
        til = {}
        for d in usable:
            score = pred[profile][d]
            im = ind_mom.get(d, {})
            if not im:
                til[d] = select(score, K[profile], ind)
                continue
            rk = pd.Series(im).rank(pct=True).to_dict()
            adj = {s: sc + 0.2 * (rk.get(ind.get(s, "?"), 0.5) - 0.5)
                   for s, sc in score.items()}
            til[d] = select(adj, K[profile], ind)
        alphas = []
        for d in usable:
            rets = [fwd[s][d] for s in til[d] if d in fwd.get(s, {})]
            if not rets:
                continue
            allr = [fwd[s][d] for pf in ("star", "main") for s in pred[pf][d]
                    if d in fwd.get(s, {})]
            if len(allr) < 30:
                continue
            alphas.append(float(np.mean(rets)) - float(np.median(allr)))
        a = np.array(alphas)
        print(f"  软倾斜(score+0.2*行业动量rank) mean={a.mean():+.2%} "
              f"t={a.mean()/(a.std(ddof=1)/np.sqrt(len(a))):+.2f} n={len(a)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
