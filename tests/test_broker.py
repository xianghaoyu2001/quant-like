"""涨跌停判定容差测试（P0-4）：一字板判定含浮点/数据容差。"""

from __future__ import annotations

from aiq.backtest.broker import BarInfo, BrokerAccount, BrokerConfig


def _acc() -> BrokerAccount:
    return BrokerAccount(BrokerConfig(initial_capital=1_000_000.0))


def test_buy_rejected_at_limit_up_with_tolerance():
    """开盘价与涨停价差 0.001 内仍视为一字涨停，拒买。"""
    acc = _acc()
    bar = BarInfo(open=11.099, limit_up=11.10, limit_down=9.0)
    assert acc.buy("2024-01-02", "600519", 100, bar) is None


def test_buy_allowed_below_limit_up():
    acc = _acc()
    bar = BarInfo(open=11.05, limit_up=11.10, limit_down=9.0)
    assert acc.buy("2024-01-02", "600519", 100, bar) is not None


def test_sell_rejected_at_limit_down_with_tolerance():
    """开盘价与跌停价差 0.001 内仍视为一字跌停，拒卖。"""
    acc = _acc()
    acc.buy("2024-01-02", "600519", 100, BarInfo(open=10.0))
    acc.next_day()
    bar = BarInfo(open=8.999, limit_up=11.0, limit_down=9.0)
    assert acc.sell("2024-01-03", "600519", 100, bar) is None


def test_sell_allowed_above_limit_down():
    acc = _acc()
    acc.buy("2024-01-02", "600519", 100, BarInfo(open=10.0))
    acc.next_day()
    bar = BarInfo(open=9.05, limit_up=11.0, limit_down=9.0)
    assert acc.sell("2024-01-03", "600519", 100, bar) is not None
