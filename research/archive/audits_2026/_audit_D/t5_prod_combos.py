# -*- coding: utf-8 -*-
"""T5 复核 T4：用**生产退出语义**直接比较"当前配置"与候选组合。

T4 的止损/移动止盈结论基于 225 笔 recommendation（选择偏差样本），且 `_sweep`
用生产语义；T5 的单因子网格默认是理想盘中止损/固定移动止盈。本脚本把两件事
对齐：生产预测逐日 top-K 面板 + 生产 exit_reasons 语义（收盘止损、浮盈才启用
动态移动止盈、high 峰值），直接配对比较**当前实盘组合**与替代组合。

只读生产库；不训练、不写库。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aiq.ml.eval_holdout import (compare_variants, rule_panel_report,
                                 top_k_by_day)
from scripts.eval_rules import (build_paths, load_bars, load_predictions,
                                load_recommendations)

PROD = {"stop_on_close": True, "trailing_mode": "dynamic",
        "trailing_profit_only": True, "peak_from_high": True}


def combos(track: str) -> list[tuple[str, dict]]:
    H = {"hold": 20}
    def r(**kw):
        return {**H, **PROD, **kw}
    if track == "main":
        return [
            ("当前实盘 8%/20%/无MA", r(stop_loss=0.08, trailing=0.20)),
            ("旧实盘 8%/10%/MA20", r(stop_loss=0.08, trailing=0.10, ma_stop=20)),
            ("12%/20%/无MA", r(stop_loss=0.12, trailing=0.20)),
            ("12%/15%/无MA", r(stop_loss=0.12, trailing=0.15)),
            ("8%/15%/无MA", r(stop_loss=0.08, trailing=0.15)),
            ("8%/10%/无MA", r(stop_loss=0.08, trailing=0.10)),
            ("12%/20%/MA10", r(stop_loss=0.12, trailing=0.20, ma_stop=10)),
            ("8%/20%/MA10", r(stop_loss=0.08, trailing=0.20, ma_stop=10)),
            ("仅止损12%", r(stop_loss=0.12)),
            ("仅止损8%", r(stop_loss=0.08)),
            ("仅移动止盈20%", r(trailing=0.20)),
            ("仅MA10", r(ma_stop=10)),
            ("σ2.0止损+20%", r(stop_sigma=2.0, trailing=0.20)),
            ("σ1.5止损+20%", r(stop_sigma=1.5, trailing=0.20)),
            ("σ2.5止损+20%", r(stop_sigma=2.5, trailing=0.20)),
            ("σ1.0止损+20%", r(stop_sigma=1.0, trailing=0.20)),
        ]
    return [
        ("当前实盘 12%/20%/无MA", r(stop_loss=0.12, trailing=0.20)),
        ("旧实盘 12%/15%/MA10", r(stop_loss=0.12, trailing=0.15, ma_stop=10)),
        ("8%/20%/无MA", r(stop_loss=0.08, trailing=0.20)),
        ("12%/15%/无MA", r(stop_loss=0.12, trailing=0.15)),
        ("12%/10%/无MA", r(stop_loss=0.12, trailing=0.10)),
        ("8%/10%/无MA", r(stop_loss=0.08, trailing=0.10)),
        ("12%/20%/MA10", r(stop_loss=0.12, trailing=0.20, ma_stop=10)),
        ("8%/20%/MA10", r(stop_loss=0.08, trailing=0.20, ma_stop=10)),
        ("仅止损8%", r(stop_loss=0.08)),
        ("仅止损12%", r(stop_loss=0.12)),
        ("仅移动止盈20%", r(trailing=0.20)),
        ("仅MA10", r(ma_stop=10)),
        ("σ2.0止损+20%", r(stop_sigma=2.0, trailing=0.20)),
        ("σ1.5止损+20%", r(stop_sigma=1.5, trailing=0.20)),
        ("σ2.5止损+20%", r(stop_sigma=2.5, trailing=0.20)),
        ("σ1.0止损+20%", r(stop_sigma=1.0, trailing=0.20)),
    ]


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
    trade_idx = {d: i for i, d in enumerate(all_dates)}
    last = all_dates[-1]
    need_start = "2026-05-01"

    out = {}
    for track in ("main", "star"):
        spec = profile_spec(cfg, track)
        k = int((spec.get("signals") or {}).get("top_k_recommend", 5))
        scores, _models, meta = load_predictions(store, track)
        picks = top_k_by_day(scores, k)
        days = [d for d in meta["days"]
                if trade_idx.get(d) is not None
                and (len(all_dates) - 1 - trade_idx[d]) >= 21]
        pk = {d: picks[d] for d in days}
        syms = sorted({s for v in pk.values() for s in v})
        bars = load_bars(store, syms, need_start, last)
        paths, skips = build_paths(pk, bars, trade_idx, all_dates, 20)
        print("\n" + "=" * 108)
        print(f"轨 {track} h=20 K={k}  决策日 {len(days)}  成本 {cost:.4f}  "
              f"生产语义 剔除 {skips}")
        print("=" * 108)
        print(f"{'组合':<24}{'逐期均值':>10}{'踩中率':>7}{'Δ vs 当前':>11}"
              f"{'HAC t':>8}{'判定':>15}{'笔数':>7}  退出原因")
        print("-" * 108)
        reports = {}
        rows = {}
        for name, rule in combos(track):
            rep = rule_panel_report(pk, paths, rule, cost_rate=cost)
            reports[name] = rep
            rows[name] = {"mean": rep["mean_net"], "hit": rep["hit_rate"],
                          "n": rep["n_trades"], "reasons": rep["reason_mix"],
                          "daily_net": rep["daily_net"]}
        cur = combos(track)[0][0]
        for name, _rule in combos(track):
            rep = reports[name]
            if name == cur:
                delta, t, verdict = "—", "—", "(当前)"
            else:
                c = compare_variants(reports[cur], rep, name_base=cur,
                                     name_var=name)
                delta = f"{c['delta'] * 100:+.2f}%"
                t = (f"{c['nw']['t_nw']:.2f}"
                     if c.get("nw") and c["nw"].get("t_nw") is not None else "—")
                verdict = c["verdict"]
            mix = " ".join(f"{x}:{y}" for x, y in list(rep["reason_mix"].items())[:3])
            print(f"{name:<24}{rep['mean_net'] * 100:>+9.2f}%"
                  f"{(rep['hit_rate'] or 0) * 100:>6.0f}%{delta:>11}{t:>8}"
                  f"{verdict:>15}{rep['n_trades']:>7}  {mix}")
        out[track] = {"k": k, "days": len(days), "cost": cost,
                      "skips": skips, "rows": rows}
    Path("research/_audit_D/t5_prod_combos.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n已写入 research/_audit_D/t5_prod_combos.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
