# -*- coding: utf-8 -*-
"""D 审计：用真实函数复现两处结构性缺陷（不依赖生产库）。

A) enforce_portfolio_caps 的 slots = n_hold + n_sell → 待卖出的持仓**占用**名额
   而非释放名额：满仓 + 卖出 N 只时，替补买入全被"持仓数已达上限"拒绝。
B) _normalize_pool(board_map) 的 pool 大小 = top_k + 该板块持仓数 →
   板块持仓越多，该板块第 2/3 名的归一化分越高（正反馈，与分散目标相反）。
C) _adaptive_trend_filter 的"全市场通过率"实为候选池通过率 →
   候选 ≤6 只时，"跳过"等价于"全部候选都不及格"。
"""
import sys

sys.path.insert(0, r"E:\ai-quant")

from aiq.signals.aggregator import _normalize_pool, combine
from aiq.signals.risk_rules import enforce_portfolio_caps
from aiq.signals.decision import _adaptive_trend_filter


def rec(sym, action="buy", score=0.9):
    return {"symbol": sym, "action": action, "final_score": score,
            "raw_score": score, "is_candidate": action == "buy",
            "confidence": 0.5, "reasons": []}


def A():
    print("=" * 70)
    print("A) enforce_portfolio_caps: slots = n_hold + n_sell")
    print("=" * 70)
    rules = {"max_positions": 8, "max_industry_frac": 0.0}
    for n_hold, n_sell in ((8, 0), (8, 1), (8, 3), (7, 1), (6, 0), (5, 3)):
        meta = {f"60{i:04d}": {"qty": 100, "avg_cost": 10, "last_price": 10}
                for i in range(n_hold)}
        recs = [rec(f"60{i:04d}", "sell") for i in range(n_sell)]
        recs += [rec(f"30{i:04d}", "buy") for i in range(5)]
        out = enforce_portfolio_caps(recs, meta, None, rules)
        got = [r["symbol"] for r in out if r["action"] == "buy"]
        want = max(0, 8 - n_hold + n_sell)
        print("  n_hold=%d n_sell=%d → 放行 buy %d 只 (期望 %d 只) %s"
              % (n_hold, n_sell, len(got), min(want, 5),
                 "OK" if len(got) == min(want, 5) else "**名额算错**"))
    print("  结论：卖出释放的名额(slots)未被承认——满仓 8 只时即使本批卖出 3 只，"
          "替补买入仍 0 只放行。")


def B():
    print("\n" + "=" * 70)
    print("B) _normalize_pool(board_map): 板块持仓数 ↑ → 该板块第 N 名分数 ↑")
    print("=" * 70)
    # 三个板块，各 20 只；板块内排名完全相同
    scores = {}
    board = {}
    for b, pfx in (("main", "60"), ("300", "30"), ("688", "68")):
        for i in range(20):
            s = f"{pfx}{i:04d}"
            scores[s] = 0.9999 - i * 0.0001     # 板块内名次
            board[s] = b
    for nh_main, nh_300, nh_688 in ((0, 0, 0), (0, 4, 3), (3, 0, 0)):
        hold = set()
        # 持仓取板块内**低分**标的（生产中多数持仓已掉出 top5——死锁的直接原因）
        for b, n, pfx in (("main", nh_main, "60"), ("300", nh_300, "30"),
                          ("688", nh_688, "68")):
            for i in range(n):
                hold.add(f"{pfx}{10 + i:04d}")
        norm = _normalize_pool(scores, holdings=hold, top_k=5, board_map=board)
        print("  持仓分布 main=%d/300=%d/688=%d:" % (nh_main, nh_300, nh_688))
        for b, pfx in (("main", "60"), ("300", "30"), ("688", "68")):
            vals = [norm[f"{pfx}{i:04d}"] for i in range(3)]
            print("    %-5s 第1/2/3名 norm = %s" % (b, ["%.4f" % v for v in vals]))
        recs = combine(scores, holdings=hold, top_k_recommend=5, board_map=board)
        top5 = [(r["symbol"], r["raw_score"]) for r in recs if r["action"] == "buy"]
        print("    combine top5:", top5)
    print("  结论：norm(第k名) = (pool-k)/pool，pool = 5 + 该板块持仓数 →")
    print("        持有多 的板块更容易再送人进来（正反馈，与'分散'相反）。")


def C():
    print("\n" + "=" * 70)
    print("C) _adaptive_trend_filter 的 pass_rate 是**候选池**通过率")
    print("=" * 70)
    import pandas as pd
    n = 80
    down = pd.DataFrame({"close": [100.0 - i for i in range(n)]})
    up = pd.DataFrame({"close": [100.0 + i for i in range(n)]})
    for name, bars_map in (
            ("1 只候选、全部跌破 MA20", {"600001": down}),
            ("2 只候选、全部跌破", {"600001": down, "600002": down}),
            ("5 只候选、全部跌破", {f"60000{i}": down for i in range(5)}),
            ("5 只候选、1 只站上", {**{f"60000{i}": down for i in range(4)},
                                "600009": up}),
    ):
        recs = [rec(s) for s in bars_map]
        out = _adaptive_trend_filter(recs, bars_map, "neutral", trend_loose=True)
        kept = sum(1 for r in out if r["action"] == "buy")
        print("  %-22s → 买入放行 %d/%d" % (name, kept, len(bars_map)))
    print("  结论：top_k=5 时 1/5=20% > 15% 阈值，'跳过'恰好等价于'全部不及格'")
    print("        → 过滤器在最该生效的时候被关掉（越弱越不拦）。")


if __name__ == "__main__":
    A()
    B()
    C()
