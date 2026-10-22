"""P0-1 / P0-2 / P0-4 回归：持仓名额记账 + 满仓死锁 + 行业补位不复活。

验收（docs/audit_20261022/D_signals.md §4.5、任务书 §验收）：
    满仓 8 只 + 本批 1 只卖出 → 下一次调用必须产出 1 只替补买入。

不跑真实决策链（无 DB / 无行情）：用构造的 recs / ml_scores / holdings_meta
直接测纯函数 enforce_portfolio_caps、holdings_rebalance_sell、
enforce_topk_industry_cap——缺陷本身就在这三条纯规则里。
"""

from __future__ import annotations

import pytest

from aiq.signals.risk_rules import (enforce_portfolio_caps,
                                    enforce_topk_industry_cap,
                                    holdings_rebalance_sell)

MAX_POS = 8


def _rec(sym: str, action: str = "hold", raw: float = 0.5,
         score: float | None = None, reasons: list[str] | None = None) -> dict:
    return {"symbol": sym, "action": action,
            "final_score": raw if score is None else score,
            "raw_score": raw, "is_candidate": action == "buy",
            "confidence": 0.5, "reasons": list(reasons or [])}


def _meta(syms, qty: int = 1000, px: float = 10.0) -> dict[str, dict]:
    return {s: {"qty": qty, "avg_cost": px, "last_price": px,
                "buy_date": "2026-09-01"} for s in syms}


def _caps(recs: list[dict], held: list[str], max_pos: int = MAX_POS) -> list[dict]:
    return enforce_portfolio_caps(recs, _meta(held), None,
                                  {"max_positions": max_pos})


def _actions(recs: list[dict], action: str) -> set[str]:
    return {r["symbol"] for r in recs if r["action"] == action}


def _held(n: int) -> list[str]:
    return [f"6000{i:02d}" for i in range(n)]


# ---------------------------- P0-1 名额记账方向 ----------------------------

@pytest.mark.parametrize("n_hold,n_sell,n_buy", [
    (8, 0, 0),   # 满仓无卖出 → 不放行（原行为正确，回归保护）
    (8, 1, 1),   # ← 旧实现：slots = 8+1 = 9 >= 8 → 0 只（换仓买入腿断裂）
    (8, 3, 3),   # ← 旧实现：slots = 11 >= 8 → 0 只
    (7, 1, 2),
    (6, 0, 2),
    (5, 3, 5),
])
def test_sell_frees_slot_for_same_batch_buy(n_hold, n_sell, n_buy):
    """P0-1：名额 = max(0, 持仓数 - 本批卖出数)——卖出释放的名额同批可用。

    旧实现 slots = n_hold + n_sell（把待卖出仓位记成**占用**名额，与注释相反），
    满仓 8 只 + 卖出 1 只 → 9 >= 8 → 0 买入。生产实证：21 个周期同周期已有卖出、
    35 只候选仍被"持仓数已达上限"拒掉。
    """
    held = _held(n_hold)
    recs = [_rec(s, "sell", raw=0.2) for s in held[:n_sell]]
    cands = [f"3000{i:02d}" for i in range(5)]
    recs += [_rec(s, "buy", raw=0.9) for s in cands]
    out = _caps(recs, held)
    assert len(_actions(out, "buy")) == min(n_buy, len(cands))


def test_sell_of_non_holding_does_not_free_slot():
    """只有"卖出的是真实持仓"才释放名额；非持仓标的的 sell 不算。"""
    held = _held(8)
    recs = [_rec("600099", "sell", raw=0.2)]        # 不在持仓里
    recs += [_rec("300001", "buy", raw=0.9)]
    out = _caps(recs, held)
    assert _actions(out, "buy") == set()
    assert any("持仓数已达上限" in x for r in out for x in r["reasons"])


# ---------------------------- P0-2 满仓死锁 ----------------------------

def test_deadlock_broken_by_full_market_target_set():
    """P0-2：无新买候选时用全市场原始分前 top_k 重建目标集 → 低分持仓让位。

    旧实现 `if not new_buys: return recs`——满仓时 combine top-K 全是已持仓，
    上游"已持仓，不加仓"把它们降级 hold → new_buys 恒空 → 永不替换 → 下周期
    完全重复（生产末 6 周期买入 0、257 周期仅 21 次替换）。
    """
    held = _held(8)
    raws = {s: 0.10 + 0.01 * i for i, s in enumerate(held)}     # 持仓全是低分
    ml = dict(raws)
    ml.update({f"3000{i:02d}": 0.90 - 0.02 * i for i in range(5)})  # 目标集最低 0.82
    recs = [_rec(s, "hold", raw=raws[s], reasons=["已持仓，不加仓"])
            for s in held]                                       # new_buys 为空
    out = holdings_rebalance_sell(recs, ml, set(held), top_k=5, max_drop=0)
    assert _actions(out, "sell") == set(held)
    assert all(any("持仓替换" in x for x in r["reasons"])
               for r in out if r["action"] == "sell")


def test_no_replacement_when_every_holding_is_in_target_set():
    """持仓本身就是全市场前 top_k（分数最高的）→ 不得无意义换手。"""
    held = _held(5)
    ml = {s: 0.90 - 0.01 * i for i, s in enumerate(held)}
    ml.update({f"3000{i:02d}": 0.50 for i in range(3)})
    recs = [_rec(s, "hold", raw=ml[s]) for s in held]
    out = holdings_rebalance_sell(recs, ml, set(held), top_k=5, max_drop=0)
    assert all(r["action"] == "hold" for r in out)


def test_max_drop_bounds_replacement_count():
    """max_drop 限单次替换只数（不一次性清仓）：只卖分数最低的 N 只。"""
    held = _held(8)
    raws = {s: 0.10 + 0.01 * i for i, s in enumerate(held)}
    ml = dict(raws)
    ml.update({f"3000{i:02d}": 0.90 - 0.02 * i for i in range(5)})
    recs = [_rec(s, "hold", raw=raws[s]) for s in held]
    out = holdings_rebalance_sell(recs, ml, set(held), top_k=5, max_drop=2)
    assert _actions(out, "sell") == {held[0], held[1]}   # 0.10 / 0.11 最低的两只


def test_replacement_still_uses_new_buy_floor():
    """有新买候选时语义不变：持仓不在目标集且低于新买最低分才让位（不卖高买低）。"""
    held = ["600001", "600002"]
    recs = [_rec("600001", "hold", raw=0.30),     # 低于新买最低 0.70 → 让位
            _rec("600002", "hold", raw=0.75),     # 高于 0.70 → 保留
            _rec("600003", "buy", raw=0.80),
            _rec("600004", "buy", raw=0.70)]
    out = holdings_rebalance_sell(recs, {"600001": 0.30, "600002": 0.75,
                                         "600003": 0.80, "600004": 0.70},
                                  set(held), top_k=5, max_drop=0)
    assert _actions(out, "sell") == {"600001"}
    assert _actions(out, "buy") == {"600003", "600004"}


def test_acceptance_full_book_one_sell_yields_one_replacement_buy():
    """验收标准：满仓 8 只 + 本批 1 只卖出 → 下一次调用产出 1 只替补买入。

    第 N 周期：满仓 8 只、无新买候选（满仓死锁形态）→ 替换逻辑让位 1 只
    （max_drop=1，最弱的 600000）。
    第 N+1 周期：持仓 7 只 + 1 只替补候选 → enforce_portfolio_caps 必须放行。
    """
    held = _held(8)
    raws = {s: 0.40 for s in held}
    raws[held[0]] = 0.10                                     # 最弱的一只
    ml = dict(raws)
    ml.update({f"3000{i:02d}": 0.98 - 0.02 * i for i in range(5)})  # 目标集最低 0.90
    recs = [_rec(s, "hold", raw=raws[s], reasons=["已持仓，不加仓"])
            for s in held]                                   # combine top-K 全被降级
    out = holdings_rebalance_sell(recs, ml, set(held), top_k=5, max_drop=1)
    assert _actions(out, "sell") == {held[0]}                # 卖出腿：1 只

    rest = [s for s in held if s != held[0]]                 # 释放 1 个名额
    nxt = [_rec(s, "hold", raw=raws[s]) for s in rest]
    nxt += [_rec("300000", "buy", raw=0.98)]
    out2 = enforce_portfolio_caps(nxt, _meta(rest), None,
                                  {"max_positions": MAX_POS})
    assert _actions(out2, "buy") == {"300000"}, \
        "卖出释放的名额必须让替补买入在同/下一周期通过"


# ---------------------------- P0-4 补位不复活 ----------------------------

def test_industry_cap_never_resurrects_killed_candidates():
    """P0-4：行业配额不足 → 少买，**不得**从 hold 候补升格 buy（补位已删除）。

    补位只检查行业配额，不看候选是被哪一层 kill 的——生产实证 25 条补位里 23 条
    在补位前已被趋势过滤/利空/LLM/超跌/冷却/持仓上限否决（600363 带立案调查 +
    LLM sell/0.9 + 超跌 -31% 仍被买入；持仓被顶到 11 只 > 上限 8）。
    """
    ind = {"600001": "银行", "600002": "银行", "600003": "银行",
           "600004": "医药", "600005": "医药"}
    recs = [
        _rec("600001", "buy", raw=0.92, score=1.0),
        _rec("600002", "buy", raw=0.90, score=0.9),
        _rec("600003", "buy", raw=0.88, score=0.8),     # 银行配额超限 → 降级
        # 以下 hold 均为"已被上游各层 kill"的候选（分数仍高，旧补位会把它们复活）
        _rec("600004", "hold", raw=0.87, score=0.7,
             reasons=["趋势过滤：未站上 MA20"]),
        _rec("600005", "hold", raw=0.86, score=0.6,
             reasons=["LLM 高确信卖出(0.9)，剔除候选"]),
    ]
    out = enforce_topk_industry_cap(recs, ind, max_per=2, top_k=5)
    assert _actions(out, "buy") == {"600001", "600002"}, "配额不足就少买，不补位"
    assert all(r["action"] == "hold" for r in out
               if r["symbol"] in ("600003", "600004", "600005"))
    assert "行业分散补位" not in "；".join(x for r in out for x in r["reasons"])


def test_caps_then_industry_cap_stays_within_max_positions():
    """P0-4：caps → ind 的执行顺序下，持仓总数不得突破 max_positions。"""
    held = _held(6)
    ind = {s: "银行" for s in held}
    ind.update({f"3000{i:02d}": "计算机" for i in range(5)})
    recs = [_rec(s, "hold", raw=0.5) for s in held]
    recs += [_rec(f"3000{i:02d}", "buy", raw=0.9, score=0.9) for i in range(5)]
    out = enforce_portfolio_caps(recs, _meta(held), ind, {"max_positions": MAX_POS})
    out = enforce_topk_industry_cap(out, ind, max_per=2, top_k=5)
    n_pos = len(held) + len(_actions(out, "buy"))
    assert n_pos <= MAX_POS, f"持仓总数 {n_pos} 超上限 {MAX_POS}（旧补位会顶到 10）"
