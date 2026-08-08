"""模拟盘实时撮合涨跌停/停牌校验测试（P0-5）。"""

from __future__ import annotations

import pandas as pd

from aiq.backtest.broker import BarInfo
from aiq.paper.account import PaperAccount
from aiq.paper.live import execute_recommendations


def _account(store) -> PaperAccount:
    cfg = {
        "paper": {"account_name": "模拟盘", "initial_capital": 1_000_000.0},
        "backtest": {"commission_rate": 0.00025, "min_commission": 5.0,
                     "stamp_tax_rate": 0.0005, "transfer_fee_rate": 0.00001,
                     "slippage": 0.001},
    }
    return PaperAccount(store, cfg)


def _recs() -> list[dict]:
    return [{"symbol": "600519", "action": "buy", "target_qty": 100,
             "ts": "2024-01-02 10:00"}]


def _snap(price: float) -> pd.DataFrame:
    return pd.DataFrame([{"symbol": "600519", "price": price, "change_pct": 0.0}])


def test_live_reject_buy_at_limit_up(store):
    """一字涨停拒买。"""
    acc = _account(store)
    bar_info = {"600519": BarInfo(open=11.0, limit_up=11.0, limit_down=9.0)}
    executed = execute_recommendations(acc, _recs(), _snap(11.0), "c1",
                                       bar_info=bar_info)
    assert executed == []


def test_live_allow_buy_below_limit_up(store):
    acc = _account(store)
    bar_info = {"600519": BarInfo(open=10.5, limit_up=11.0, limit_down=9.0)}
    executed = execute_recommendations(acc, _recs(), _snap(10.5), "c1",
                                       bar_info=bar_info)
    assert len(executed) == 1


def test_live_reject_sell_at_limit_down(store):
    """一字跌停拒卖。"""
    acc = _account(store)
    acc.broker.buy("2024-01-02 09:30", "600519", 100, BarInfo(open=10.0))
    acc.broker.next_day()
    recs = [{"symbol": "600519", "action": "sell", "target_qty": 100,
             "ts": "2024-01-03 10:00"}]
    bar_info = {"600519": BarInfo(open=9.0, limit_up=11.0, limit_down=9.0)}
    executed = execute_recommendations(acc, recs, _snap(9.0), "c2",
                                       bar_info=bar_info)
    assert executed == []


def test_live_no_bar_info_fallback(store):
    """不传 bar_info 时退化为仅价格撮合（向后兼容）。"""
    acc = _account(store)
    executed = execute_recommendations(acc, _recs(), _snap(10.5), "c1")
    assert len(executed) == 1


def test_live_buy_only_delta(store):
    """已持有 ≥ 目标持仓时不重复买入（Codex P1 防重复买入）。"""
    acc = _account(store)
    acc.broker.buy("2024-01-02 09:30", "600519", 100, BarInfo(open=10.0))
    recs = [{"symbol": "600519", "action": "buy", "target_qty": 100,
             "ts": "2024-01-02 10:00"}]
    executed = execute_recommendations(acc, recs, _snap(10.5), "c1")
    assert executed == []


def test_live_buy_delta_only(store):
    """部分持仓时只买差额。"""
    from aiq.backtest.broker import Position
    acc = _account(store)
    acc.broker.positions["600519"] = Position(symbol="600519", qty=100, available_qty=100)
    recs = [{"symbol": "600519", "action": "buy", "target_qty": 200,
             "ts": "2024-01-02 10:00"}]
    executed = execute_recommendations(acc, recs, _snap(10.5), "c1")
    assert len(executed) == 1
    assert executed[0]["qty"] == 100                # 只补差额


def test_live_sell_all_when_target_zero(store):
    """卖出目标为 0（清仓）：卖出当前全部可卖。"""
    acc = _account(store)
    acc.broker.buy("2024-01-02 09:30", "600519", 100, BarInfo(open=10.0))
    acc.broker.next_day()
    recs = [{"symbol": "600519", "action": "sell", "target_qty": 0,
             "ts": "2024-01-03 10:00"}]
    executed = execute_recommendations(acc, recs, _snap(10.5), "c2")
    assert len(executed) == 1
    assert executed[0]["side"] == "sell"
    assert executed[0]["qty"] == 100


def test_live_sell_partial_target_qty(store):
    """部分卖出：target_qty 指定数量（熔断减半等），只卖目标不超卖。"""
    acc = _account(store)
    acc.broker.buy("2024-01-02 09:30", "600519", 100, BarInfo(open=10.0))
    acc.broker.next_day()
    recs = [{"symbol": "600519", "action": "sell", "target_qty": 30,
             "ts": "2024-01-03 10:00"}]
    executed = execute_recommendations(acc, recs, _snap(10.5), "c2")
    assert len(executed) == 1
    assert executed[0]["side"] == "sell"
    assert executed[0]["qty"] == 30
    assert acc.broker.positions["600519"].qty == 70      # 剩余持仓保留


def test_live_sell_target_qty_capped_by_available(store):
    """部分卖出目标超过可卖数量 → 只卖可卖（不超卖）。"""
    acc = _account(store)
    acc.broker.buy("2024-01-02 09:30", "600519", 100, BarInfo(open=10.0))
    acc.broker.next_day()
    recs = [{"symbol": "600519", "action": "sell", "target_qty": 500,
             "ts": "2024-01-03 10:00"}]
    executed = execute_recommendations(acc, recs, _snap(10.5), "c2")
    assert len(executed) == 1
    assert executed[0]["qty"] == 100
    assert "600519" not in acc.broker.positions      # 全部卖完清仓
