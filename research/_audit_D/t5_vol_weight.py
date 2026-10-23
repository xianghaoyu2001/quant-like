# -*- coding: utf-8 -*-
"""T5 补测 T1 的"仓位∝1/σ"：同一批 top-K 上，等权 vs 逆波动率加权。

口径与生产一致：生产语义退出（收盘止损/动态浮盈移动止盈/high 峰值）、
h=20、扣 30bp。逆波动率权重按当日组合归一化（满仓），上下限 0.5~2× 基础权重
（对应 config position_sigma_floor_mult/cap_mult）。只读生产库。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aiq.ml.eval_holdout import (compare_variants, rule_panel_report,
                                 simulate_holding, top_k_by_day)
from scripts.eval_rules import (build_paths, load_bars, load_predictions)

PROD = {"hold": 20, "stop_on_close": True, "trailing_mode": "dynamic",
        "trailing_profit_only": True, "peak_from_high": True}


def daily_weighted(picks, paths, rule, cost, mode, lo=0.5, hi=2.0):
    out = []
    wstats = []
    for day in sorted(picks):
        rets, sig = [], []
        for sym in picks[day]:
            p = paths.get((day, sym))
            if not p:
                continue
            try:
                rets.append(simulate_holding(p, rule, cost)["net_ret"])
            except ValueError:
                continue
            s = p.get("sigma_h")
            sig.append(float(s) if s is not None and np.isfinite(s) and s > 0
                       else np.nan)
        if len(rets) < 1:
            continue
        rets = np.asarray(rets, float)
        sig = np.asarray(sig, float)
        n = len(rets)
        if mode == "equal" or not np.isfinite(sig).any():
            w = np.full(n, 1.0 / n)
        else:
            # 缺 σ 的用当日中位 σ（不放大不缩小）
            med = float(np.nanmedian(sig))
            sig = np.where(np.isfinite(sig), sig, med)
            raw = med / sig                      # 1/σ，以中位为 1×
            w = np.clip(raw, lo, hi)
            w = w / w.sum()
        out.append([day, float(np.dot(w, rets))])
        wstats.append((w.min(), w.max()))
    return out, wstats


def main() -> int:
    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore
    from aiq.profiles import profile_spec

    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    bt = cfg["backtest"]
    cost = (2 * float(bt["commission_rate"]) + float(bt["stamp_tax_rate"])
            + 2 * float(bt["slippage"]))
    all_dates = [r["trade_date"] for r in store.query(
        "SELECT DISTINCT trade_date FROM daily_bar ORDER BY trade_date")]
    tix = {d: i for i, d in enumerate(all_dates)}
    last = all_dates[-1]
    blob = {}
    for track in ("main", "star"):
        spec = profile_spec(cfg, track)
        k = int((spec.get("signals") or {}).get("top_k_recommend", 5))
        scores, _m, meta = load_predictions(store, track)
        picks = top_k_by_day(scores, k)
        days = [d for d in meta["days"]
                if tix.get(d) is not None
                and (len(all_dates) - 1 - tix[d]) >= 21]
        pk = {d: picks[d] for d in days}
        syms = sorted({s for v in pk.values() for s in v})
        bars = load_bars(store, syms, "2026-05-01", last)
        paths, skips = build_paths(pk, bars, tix, all_dates, 20)
        print("\n" + "=" * 100)
        print(f"轨 {track}  K={k}  决策日 {len(days)}  剔除 {skips}")
        print("=" * 100)
        rule = dict(PROD)
        if track == "main":
            rule["stop_loss"] = 0.08
        else:
            rule["stop_loss"] = 0.12
        eq, _ = daily_weighted(pk, paths, rule, cost, "equal")
        iv, ws = daily_weighted(pk, paths, rule, cost, "invvol")
        rep = rule_panel_report(pk, paths, rule, cost)
        print(f"等权均值 {np.mean([v for _d, v in eq])*100:+.2f}%   "
              f"逆波动率均值 {np.mean([v for _d, v in iv])*100:+.2f}%   "
              f"（单因子基线 {rep['mean_net']*100:+.2f}%）")
        c = compare_variants({"daily_net": eq}, {"daily_net": iv},
                             name_base="equal", name_var="invvol", hac_lags=20)
        t = (c.get("nw") or {}).get("t_nw")
        print(f"Δ(逆波动率-等权) {c['delta']*100:+.2f}%  "
              f"HAC t={('—' if t is None else f'{t:+.2f}')}  {c['verdict']}")
        se = np.array([a for a, _b in ws])
        sb = np.array([b for _a, b in ws])
        print(f"权重范围（归一化后）：最小 p10 {np.quantile(se,0.1):.3f} / "
              f"最大 p90 {np.quantile(sb,0.9):.3f}；"
              f"实际 max/min = {sb.max()/max(se.min(),1e-9):.1f}×")
        blob[track] = {"equal": eq, "invvol": iv, "delta": c["delta"],
                       "t": t, "verdict": c["verdict"], "k": k}
    Path("research/_audit_D/t5_vol_weight.json").write_text(
        json.dumps(blob, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n已写入 research/_audit_D/t5_vol_weight.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
