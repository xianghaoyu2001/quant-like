"""回测引擎时序测试：末日信号不成交；成交日 = T 后首个交易日。"""

from __future__ import annotations

import pandas as pd

from aiq.backtest.engine import run_backtest

CFG = {"initial_capital": 1_000_000.0, "commission_rate": 0.00025,
       "min_commission": 5.0, "stamp_tax_rate": 0.0005,
       "transfer_fee_rate": 0.00001, "slippage": 0.001}


def _bars(dates: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    for sym in ["600519", "600000", "000001"]:
        rows = []
        for i, d in enumerate(dates):
            price = 10.0 + i
            rows.append({"symbol": sym, "trade_date": d, "open": price,
                         "close": price + 0.1, "high": price + 0.2,
                         "low": price - 0.1, "limit_up": price * 1.1,
                         "limit_down": price * 0.9, "suspended": 0})
        out[sym] = pd.DataFrame(rows)
    return out


def test_last_day_signal_not_executed():
    """末日信号无 T+1 执行日：不产生成交，但净值仍标记到末日。"""
    dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    bars = _bars(dates)
    signals = {"2024-01-02": [("600519", 0.9)], "2024-01-05": [("600000", 0.8)]}
    res = run_backtest(CFG, signals, bars, top_k=1)
    exec_dates = [t["ts"] for t in res.trades]
    assert "2024-01-05" not in exec_dates       # 末日信号未成交
    assert res.dates[-1] == "2024-01-05"        # 净值覆盖到末日


def test_exec_date_is_next_trade_day():
    """成交发生在 T 后首个交易日（即使该日无信号），而非 T 当日。"""
    dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    bars = _bars(dates)
    signals = {"2024-01-02": [("600519", 0.9)]}
    res = run_backtest(CFG, signals, bars, top_k=1)
    assert len(res.trades) == 1
    assert res.trades[0]["ts"] == "2024-01-03"
    assert res.trades[0]["side"] == "buy"


def test_skip_day_between_signals():
    """决策日不连续时（停牌/无信号日），成交仍发生在 T 的下一个交易日。"""
    dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    bars = _bars(dates)
    # 决策日 01-02 与 01-04 之间隔了 01-03
    signals = {"2024-01-02": [("600519", 0.9)], "2024-01-04": [("600000", 0.8)]}
    res = run_backtest(CFG, signals, bars, top_k=1)
    exec_dates = [t["ts"] for t in res.trades]
    assert "2024-01-03" in exec_dates           # 01-02 信号在 01-03 成交
    assert "2024-01-05" in exec_dates           # 01-04 信号在 01-05 成交


# ---------------- 每日再平衡（P0-3） ----------------

def _run_with_provider(dates, provider, threshold=0.05):
    bars = _bars(dates)
    signals = {d: [] for d in dates}            # 决策日由 signals keys 驱动
    return run_backtest(CFG, signals, bars, top_k=1,
                        target_provider=lambda d, b=None: provider.get(d, {}),
                        rebalance_threshold=threshold)


def test_rebalance_reduces_position():
    """权重 0.4 → 0.2 触发减仓（已持仓可再平衡，不再只做一次建仓）。"""
    dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    provider = {"2024-01-02": {"600519": 0.4}, "2024-01-03": {"600519": 0.2}}
    res = _run_with_provider(dates, provider)
    sides = [t["side"] for t in res.trades]
    assert sides[0] == "buy"
    assert "sell" in sides                        # 减仓发生
    # 末次净值仍为正（持仓未清空）
    assert res.equity_curve[-1] > 0


def test_rebalance_adds_position():
    """权重 0.2 → 0.4 触发加仓（买入发生在已持仓之上）。"""
    dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    provider = {"2024-01-02": {"600519": 0.2}, "2024-01-03": {"600519": 0.4}}
    res = _run_with_provider(dates, provider)
    sides = [t["side"] for t in res.trades]
    assert sides.count("buy") >= 2                # 建仓 + 加仓


def test_no_trade_within_threshold():
    """权重差 0.01 < 默认阈值 0.05：不触发调仓。"""
    dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    provider = {"2024-01-02": {"600519": 0.4}, "2024-01-03": {"600519": 0.41}}
    res = _run_with_provider(dates, provider)
    assert len(res.trades) == 1                   # 仅建仓一笔



def test_risk_sell_executes_next_trade_day_not_same_day():
    """收盘触发风控卖出后，必须下一交易日开盘成交（防前视/当日买卖）。"""
    dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    bars = _bars(dates)
    signals = {"2024-01-02": [("600519", 0.9)]}
    res = run_backtest(CFG, signals, bars, top_k=1,
                       news_by_date={"2024-01-03": {"600519": -0.5}})
    trades = res.trades
    assert [t["side"] for t in trades] == ["buy", "sell"]
    assert trades[0]["ts"] == "2024-01-03"          # T+1 买入
    assert trades[1]["ts"] == "2024-01-04"          # 风控卖出在下一交易日