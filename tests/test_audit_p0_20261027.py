"""2026-10-27 审计回归：先卖后买 + 当日买入不做替换卖出。

对应审计条目：
- t3 P1（执行顺序）：AggregateStage 的 active_recs 按 final_score 降序（buys 在前），
  满仓换仓时新买入先抢剩余现金 → broker 按现金缩量 → 新仓只建成一小部分，
  后续卖出释放的现金本周期不再用于买入（生产实测 main 轨利用率 21.3%）。
- t3 P1（T+1）：holdings_rebalance_sell 无 bought_today 守卫，当日买入的股票
  当周期就生成"替换卖出"，A 股 T+1 必然无法成交（生产实证 2026-10-27 601952）。
"""

from __future__ import annotations

import pandas as pd

from aiq.backtest.broker import BarInfo
from aiq.paper.account import PaperAccount
from aiq.paper.live import execute_recommendations
from aiq.signals.risk_rules import holdings_rebalance_sell


def _rec(sym: str, action: str = "hold", raw: float = 0.5) -> dict:
    return {"symbol": sym, "action": action, "final_score": raw, "raw_score": raw,
            "is_candidate": action == "buy", "confidence": 0.5, "reasons": []}


def _account(store) -> PaperAccount:
    cfg = {
        "paper": {"account_name": "模拟盘", "initial_capital": 1_000_000.0},
        "backtest": {"commission_rate": 0.00025, "min_commission": 5.0,
                     "stamp_tax_rate": 0.0005, "transfer_fee_rate": 0.00001,
                     "slippage": 0.0},
    }
    return PaperAccount(store, cfg)


def _snap(*pairs) -> pd.DataFrame:
    return pd.DataFrame([{"symbol": s, "price": p, "change_pct": 0.0}
                         for s, p in pairs])


# ---------------------------------------------------------------- T+1 守卫

def test_rebalance_sell_skips_bought_today():
    """当日买入的持仓即使分数低于目标集，也不得生成替换卖出。"""
    recs = [_rec("600000", "hold", raw=0.30), _rec("600001", "buy", raw=0.60)]
    out = holdings_rebalance_sell(
        recs, {"600000": 0.30, "600001": 0.60}, {"600000"},
        top_k=5, max_drop=0, bought_today={"600000"})
    assert {r["symbol"] for r in out if r["action"] == "sell"} == set()


def test_rebalance_sell_still_sells_old_holding():
    """非当日买入的持仓仍按"不卖高买低"逻辑让位（守卫不误伤）。"""
    recs = [_rec("600000", "hold", raw=0.30), _rec("600001", "buy", raw=0.60)]
    out = holdings_rebalance_sell(
        recs, {"600000": 0.30, "600001": 0.60}, {"600000"},
        top_k=5, max_drop=0, bought_today=set())
    assert {r["symbol"] for r in out if r["action"] == "sell"} == {"600000"}


# ------------------------------------------------------------ 先卖后买撮合

def test_execute_sells_before_buys_uses_sell_proceeds(store):
    """满仓换仓：买入前必须先卖出，卖出所得可即时用于买入。

    构造：现金被持仓吃光（~2 万），同时有 1 笔卖出（~98 万）和 1 笔买入（5 万）。
    先卖后买 → 买入足额成交；若按原顺序（买在前）→ 只能成交约 2 万 / 10 元 = 2000 股。
    """
    acc = _account(store)
    acc.broker.buy("2024-01-02 09:30", "600000", 98_000, BarInfo(open=10.0))
    acc.broker.next_day()   # T+1：可卖
    cash_before = acc.broker.cash
    assert cash_before < 50_000, f"测试前提：现金应不足，实际 {cash_before}"

    recs = [
        # 故意把买单排在前面（AggregateStage 的真实顺序）
        {"symbol": "600519", "action": "buy", "target_qty": 5_000,
         "ts": "2024-01-03 10:00"},
        {"symbol": "600000", "action": "sell", "target_qty": 0,
         "ts": "2024-01-03 10:00"},
    ]
    snap = _snap(("600519", 10.0), ("600000", 10.0))
    executed = execute_recommendations(acc, recs, snap, "c1")

    sides = [t["side"] for t in executed]
    assert sides == ["sell", "buy"], f"成交顺序应为先卖后买，实际 {sides}"
    buy = [t for t in executed if t["side"] == "buy"][0]
    assert buy["qty"] == 5_000, f"卖出资金应可用于买入，实际只成交 {buy['qty']} 股"
