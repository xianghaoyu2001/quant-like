# -*- coding: utf-8 -*-
"""D 审计：行业分散补位绕过 max_positions 的复现（真实函数）。"""
import sys

sys.path.insert(0, r"E:\ai-quant")

from aiq.signals.risk_rules import enforce_portfolio_caps, enforce_topk_industry_cap


def rec(sym, action, score):
    return {"symbol": sym, "action": action, "final_score": score,
            "raw_score": score, "is_candidate": action == "buy",
            "confidence": 0.5, "reasons": []}


def run(n_hold, max_pos=8, max_per=2, top_k=5, n_buy=5):
    meta = {f"60{i:04d}": {"qty": 100, "avg_cost": 10.0, "last_price": 10.0}
            for i in range(n_hold)}
    ind = {f"60{i:04d}": f"行业{i}" for i in range(n_hold)}
    recs = []
    # 5 个候选，分数递减，行业互不相同
    for i in range(n_buy):
        s = f"30{i:04d}"
        recs.append(rec(s, "buy", 0.99 - i * 0.01))
        ind[s] = f"新行业{i}"
    out = enforce_portfolio_caps(recs, meta, ind, {"max_positions": max_pos,
                                                   "max_industry_frac": 0.0})
    after_caps = sum(1 for r in out if r["action"] == "buy")
    out = enforce_topk_industry_cap(out, ind, max_per=max_per, top_k=top_k)
    after_ind = sum(1 for r in out if r["action"] == "buy")
    print("  n_hold=%2d  max_pos=%d  top_k=%d   候选=%d  "
          "caps 后 buy=%d  →  行业补位后 buy=%d  →  组合总数=%d %s" % (
              n_hold, max_pos, top_k, n_buy, after_caps, after_ind,
              n_hold + after_ind,
              "**超上限**" if n_hold + after_ind > max_pos else "ok"))
    promoted = [r["symbol"] for r in out
                if r["action"] == "buy" and "行业分散补位" in " ".join(r["reasons"])]
    if promoted:
        print("     补位升格:", promoted)
    return n_hold + after_ind


print("=" * 74)
print("enforce_portfolio_caps → enforce_topk_industry_cap 顺序（aggregate.py:97/102）")
print("=" * 74)
for n_hold in (3, 4, 5, 6, 7):
    run(n_hold)
print()
print("说明：补位逻辑（risk_rules.py:327-339）只检查「行业配额」，不复查 max_positions——")
print("      caps 刚刚以「持仓数已达上限」降级的候选会被原样升格回 buy。")
