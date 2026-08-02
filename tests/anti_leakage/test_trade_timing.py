"""成交时序：T+1、整数股、涨跌停、停牌约束。"""

from __future__ import annotations

from aiq.backtest.broker import BarInfo, BrokerAccount, BrokerConfig


def _broker(initial: float = 100000.0) -> BrokerAccount:
    return BrokerAccount(BrokerConfig(initial_capital=initial, slippage=0.0))


def test_buy_creates_t1_unavailable():
    b = _broker()
    trade = b.buy("2024-06-10", "688981", 1000, BarInfo(open=50.0))
    assert trade is not None
    pos = b.positions["688981"]
    assert pos.qty == 1000
    assert pos.available_qty == 0, "T+1：当日买入不可卖"


def test_sell_respects_t1():
    b = _broker()
    b.buy("2024-06-10", "688981", 1000, BarInfo(open=50.0))
    # 当日卖：无可卖数量 → 不成交
    assert b.sell("2024-06-10", "688981", 500, BarInfo(open=55.0)) is None
    b.next_day()  # T+1 结算
    t = b.sell("2024-06-11", "688981", 500, BarInfo(open=55.0))
    assert t is not None and t.qty == 500


def test_star_lot_rounding():
    b = _broker()
    t = b.buy("d", "688981", 150, BarInfo(open=50.0))  # 低于 200 → 升到 200
    assert t is not None and t.qty == 200
    t2 = b.buy("d", "600519", 250, BarInfo(open=50.0))  # 主板 → 100 整数倍
    assert t2 is not None and t2.qty == 200


def test_limit_up_blocks_buy():
    b = _broker()
    t = b.buy("d", "688981", 1000, BarInfo(open=60.0, limit_up=60.0))  # 一字涨停
    assert t is None


def test_limit_down_blocks_sell():
    b = _broker()
    b.buy("d1", "688981", 1000, BarInfo(open=50.0))
    b.next_day()
    t = b.sell("d2", "688981", 500, BarInfo(open=45.0, limit_down=45.0))  # 一字跌停
    assert t is None


def test_suspended_blocks():
    b = _broker()
    assert b.buy("d", "688981", 1000, BarInfo(open=50.0, suspended=True)) is None
