# -*- coding: utf-8 -*-
"""t3 审计 D16–D20 回归（2026-10-27）：回测引擎 / 撮合层机械口径修复。

对应审计条目（E:\\西西弗斯\\audit\\t3-signal-portfolio.md）：
- D16 backtest.fill_on 配置从未被消费 → 引擎支持 fill_on="same_close"（信号当日
  收盘成交），默认 "next_open" 保持旧行为（t3 §0-15 / §5.6）。
- D17 broker.round_sell_qty 原样返回 → 非科创板卖出向下取整到 100 股（不足 100
  则零股一次性全卖）；科创板 1 股递增（t3 §0-15 / §4.4）。
- D18 卖出 pnl 漏算买入费用 → Position.buy_fee 累计，卖出按比例分摊扣除（同 §4.4）。
- D19 停牌/缺价持仓按 avg_cost 估值 → 用最后已知收盘价（同 §4.4）。
- D20 days_held 买入当日即 +1（实盘 compute_hold_days 买入当日=0）→ 时间止损
  比实盘早 1 个交易日（t3 §0-12 / §4.3）。
"""
from __future__ import annotations

import pandas as pd
import pytest

from aiq.backtest.broker import (BarInfo, BrokerAccount, BrokerConfig, Position,
                                 round_sell_qty)
from aiq.backtest.engine import run_backtest

CFG0 = {
    "initial_capital": 1_000_000.0,
    "commission_rate": 0.0,
    "min_commission": 0.0,
    "stamp_tax_rate": 0.0,
    "transfer_fee_rate": 0.0,
    "slippage": 0.0,
}


def _cfg(fill_on: str | None = None, risk: dict | None = None) -> dict:
    bt = dict(CFG0)
    if fill_on is not None:
        bt["fill_on"] = fill_on
    cfg: dict = {"backtest": bt}
    if risk is not None:
        cfg["risk_rules"] = risk
    return cfg


def _bars(sym: str, dates: list[str], rows: list[dict]) -> dict[str, pd.DataFrame]:
    """构造单只标的日线：dates 与 rows 等长（rows 缺省 = 平价 10 元/无约束）。"""
    default = {"open": 10.0, "close": 10.0, "high": 10.0, "low": 10.0,
               "limit_up": 1000.0, "limit_down": 0.01, "suspended": 0}
    out = []
    for d, r in zip(dates, rows):
        row = {"symbol": sym, "trade_date": d, **default, **r}
        out.append(row)
    return {sym: pd.DataFrame(out)}


# ===========================================================================
# D16：backtest.fill_on 接线（默认 next_open 逐字节不变；same_close 当日收盘成交）
# ===========================================================================

_D16_DATES = ["2026-05-05", "2026-05-06", "2026-05-07"]
_D16_ROWS = [
    {"open": 10.0, "close": 20.0},   # D0：开盘 10 / 收盘 20（两个口径价差 2 倍）
    {"open": 11.0, "close": 21.0},   # D1
    {"open": 12.0, "close": 22.0},   # D2
]
_D16_SIG = {_D16_DATES[0]: [("600001", 0.9)]}


def test_fill_on_default_is_next_open_unchanged():
    """默认（未配置 / 显式 next_open）：继续按 T+1 开盘价成交 = 旧行为。"""
    bars = _bars("600001", _D16_DATES, _D16_ROWS)
    for cfg in (_cfg(), _cfg("next_open")):
        res = run_backtest(cfg, _D16_SIG, bars, top_k=1, trade_dates=_D16_DATES)
        assert len(res.trades) == 1
        t = res.trades[0]
        assert t["ts"] == _D16_DATES[1]          # T+1 成交
        assert t["price"] == pytest.approx(11.0)  # 成交价 = T+1 开盘


def test_fill_on_same_close_fills_on_signal_day_close():
    """same_close：信号当日（D0）按**收盘价 20** 成交，而非次日开盘 11。"""
    bars = _bars("600001", _D16_DATES, _D16_ROWS)
    res = run_backtest(_cfg("same_close"), _D16_SIG, bars, top_k=1,
                       trade_dates=_D16_DATES)
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t["ts"] == _D16_DATES[0]           # 成交日 = 信号日
    assert t["price"] == pytest.approx(20.0)  # 成交价 = 当日收盘


def test_fill_on_unknown_value_falls_back_to_next_open():
    """未知 fill_on 值：告警并回退 next_open（口径不得静默改变）。"""
    bars = _bars("600001", _D16_DATES, _D16_ROWS)
    res = run_backtest(_cfg("same_day"), _D16_SIG, bars, top_k=1,
                       trade_dates=_D16_DATES)
    assert res.trades[0]["ts"] == _D16_DATES[1]
    assert res.trades[0]["price"] == pytest.approx(11.0)


def test_fill_on_same_close_keeps_signal_day_set():
    """same_close 与 next_open 用同一批信号日：只在成交价/成交日上不同。

    两个决策日 D0/D2（每期 _rebal=1）：next_open 成交在 D1/D3*；same_close 成交
    在 D0/D2——成交笔数相同，且 D2 的信号在 next_open 口径下因"末日无执行日"
    而不成交，same_close 口径下同样不成交（保持同一节拍，A/B 只变一个变量）。
    """
    dates = [f"2026-05-0{d}" for d in range(5, 9)]  # 05-05..05-08
    rows = [{"open": 10.0, "close": 20.0}, {"open": 11.0, "close": 21.0},
            {"open": 12.0, "close": 22.0}, {"open": 13.0, "close": 23.0}]
    # 两只不同标的各自只在 D0 / D2 出现一次买入候选（避免"已持仓→减仓"混淆）
    bars = {**_bars("600001", dates, rows), **_bars("600002", dates, rows)}
    sig = {dates[0]: [("600001", 0.9)], dates[2]: [("600002", 0.9)]}
    r_next = run_backtest(_cfg("next_open"), sig, bars, top_k=1, trade_dates=dates)
    r_same = run_backtest(_cfg("same_close"), sig, bars, top_k=1, trade_dates=dates)
    ts_next = {t["ts"] for t in r_next.trades if t["side"] == "buy"}
    ts_same = {t["ts"] for t in r_same.trades if t["side"] == "buy"}
    assert ts_next == {dates[1], dates[3]}, ts_next
    assert ts_same == {dates[0], dates[2]}, ts_same


# ===========================================================================
# D17：卖出整手约束
# ===========================================================================

def test_round_sell_qty_lot_rules():
    """非科创板向下取整到 100 股；不足 100 股零股全卖；科创板 1 股递增。"""
    assert round_sell_qty("600000", 0) == 0
    assert round_sell_qty("600000", -5) == 0
    assert round_sell_qty("600000", 50) == 50        # 不足 1 手 → 零股一次性全卖
    assert round_sell_qty("600000", 100) == 100
    assert round_sell_qty("600000", 150) == 100      # 向下取整（不四舍五入）
    assert round_sell_qty("600000", 999) == 900
    assert round_sell_qty("300001", 250) == 200      # 创业板同为主板整手规则
    assert round_sell_qty("688001", 137) == 137      # 科创板 1 股递增
    assert round_sell_qty("689009", 250) == 250      # 科创板 CDR（689）同样


def _zero_fee_account() -> BrokerAccount:
    return BrokerAccount(BrokerConfig(
        initial_capital=1_000_000.0, commission_rate=0.0, min_commission=0.0,
        stamp_tax_rate=0.0, transfer_fee_rate=0.0, slippage=0.0))


def test_broker_sell_partial_rounds_down_to_lot():
    """部分减仓 120 股 → 只能卖 100 股（旧实现原样卖 120，实盘会拒单）。"""
    acc = _zero_fee_account()
    acc.positions["600000"] = Position(symbol="600000", qty=150,
                                       available_qty=150, avg_cost=10.0)
    t = acc.sell("2026-05-06", "600000", 120, BarInfo(open=10.0))
    assert t is not None and t.qty == 100
    assert acc.positions["600000"].qty == 50


def test_broker_sell_full_close_allows_odd_lot():
    """全仓卖出（含零股余额）允许一次卖完——否则零股永远卖不掉。"""
    acc = _zero_fee_account()
    acc.positions["688001"] = Position(symbol="688001", qty=137,
                                       available_qty=137, avg_cost=10.0)
    t = acc.sell("2026-05-06", "688001", 137, BarInfo(open=10.0))
    assert t is not None and t.qty == 137

    acc2 = _zero_fee_account()
    acc2.positions["600000"] = Position(symbol="600000", qty=150,
                                        available_qty=150, avg_cost=10.0)
    t2 = acc2.sell("2026-05-06", "600000", 150, BarInfo(open=10.0))
    assert t2 is not None and t2.qty == 150
    assert "600000" not in acc2.positions


# ===========================================================================
# D18：卖出 pnl 扣除买入费用
# ===========================================================================

def _fee_account() -> BrokerAccount:
    """只有佣金（0.1%、无最低）的账户：买/卖费用可手算。"""
    return BrokerAccount(BrokerConfig(
        initial_capital=1_000_000.0, commission_rate=0.001, min_commission=0.0,
        stamp_tax_rate=0.0, transfer_fee_rate=0.0, slippage=0.0))


def test_sell_pnl_deducts_full_buy_fee():
    """买入费 1.0（100 股 × 10 元 × 0.1%）必须从实现盈亏里扣掉。

    旧口径 pnl=(11-10)*100-1.1=98.9（漏买费）；正确净盈亏
    = 卖出回款 1098.9 - 买入成本 1001.0 = 97.9 = 100 - 1.1 - 1.0。
    """
    acc = _fee_account()
    buy = acc.buy("2026-05-05", "600000", 100, BarInfo(open=10.0))
    assert buy.fee == pytest.approx(1.0)
    pos = acc.positions["600000"]
    assert pos.buy_fee == pytest.approx(1.0)
    acc.next_day()
    sell = acc.sell("2026-05-06", "600000", 100, BarInfo(open=11.0))
    assert sell.fee == pytest.approx(1.1)
    assert sell.pnl == pytest.approx((11.0 - 10.0) * 100 - 1.1 - 1.0)
    assert sell.pnl == pytest.approx(97.9)
    assert pos.realized_pnl == pytest.approx(97.9)


def test_partial_sell_allocates_buy_fee_proportionally():
    """分两笔卖出：买入费按卖出数量比例分摊，剩余持仓保留剩余费用。"""
    acc = _fee_account()
    acc.buy("2026-05-05", "600000", 200, BarInfo(open=10.0))   # 买费 = 2.0
    pos = acc.positions["600000"]
    assert pos.buy_fee == pytest.approx(2.0)
    acc.next_day()
    sell = acc.sell("2026-05-06", "600000", 100, BarInfo(open=11.0))
    assert sell.pnl == pytest.approx(100.0 - 1.1 - 1.0)         # 分摊买费 1.0
    assert pos.buy_fee == pytest.approx(1.0)                    # 剩一半
    assert pos.realized_pnl == pytest.approx(97.9)


# ===========================================================================
# D19：停牌/缺 bar 持仓按最后已知收盘价估值
# ===========================================================================

def test_missing_bar_values_position_at_last_close():
    """D1 收盘 100 元后 D2 缺 bar：净值必须延续 100 元，不得退回 avg_cost(10)。"""
    dates = ["2026-05-05", "2026-05-06", "2026-05-07", "2026-05-08"]
    # D2（05-07）完全缺 bar（停牌）；D3 复牌
    rows = [
        {"open": 10.0, "close": 10.0},
        {"open": 10.0, "close": 100.0},
        {"open": 100.0, "close": 100.0},
    ]
    df = _bars("600001", [dates[0], dates[1], dates[3]], rows)["600001"]
    bars = {"600001": df}
    res = run_backtest(_cfg(), {dates[0]: [("600001", 0.9)]}, bars,
                       top_k=1, trade_dates=dates)
    assert len(res.trades) == 1 and res.trades[0]["ts"] == dates[1]
    eq = res.equity_curve
    assert len(eq) == len(dates)
    # D1 收盘 100 元 → 市值 = 30000 股 × 100（成交 30% 仓位）
    assert eq[1] > 3_000_000
    # D2 缺 bar：旧实现退回 avg_cost(10) → 净值掉回 ~1,000,000；新实现沿用最后收盘
    assert eq[2] == pytest.approx(eq[1], rel=1e-9), (
        f"D2 缺 bar 时净值应沿用最后已知收盘价：D1={eq[1]:,.0f} D2={eq[2]:,.0f}")
    assert eq[2] > 3_000_000


# ===========================================================================
# D20：买入当日 days_held=0（时间止损不得早 1 个交易日）
# ===========================================================================

def test_time_stop_not_one_day_early():
    """time_stop_days=3：买入日=0，第 3 个交易日收盘触发 → 次日开盘卖出。

    旧口径买入当日即 +1（=1），D3 收盘 days_held 已到 3 → 提前在 D4 卖出；
    正确口径 D4 收盘才到 3 → D5 开盘卖出。
    """
    dates = [f"2026-06-{d:02d}" for d in range(1, 13)]
    bars = _bars("600001", dates, [{} for _ in dates])
    risk = {"enabled": True, "time_stop_days": 3, "stop_loss_pct": 0.99,
            "trailing_stop_pct": 0.99, "ma_stop_period": 0,
            "event_sell_threshold": -99.0, "max_positions": 0,
            "sell_high_rsi": False, "sell_high_bias": 0.0, "sell_high_mom": False}
    res = run_backtest(_cfg(risk=risk), {dates[0]: [("600001", 0.9)]}, bars,
                       top_k=1, trade_dates=dates)
    sides = [(t["side"], t["ts"]) for t in res.trades]
    assert sides[0][0] == "buy" and sides[0][1] == dates[1]   # T+1 买入
    sells = [t for t in res.trades if t["side"] == "sell"]
    assert len(sells) == 1, f"应恰有一笔时间止损卖出，实际 {sides}"
    # 买入日 dates[1]=0；dates[2]=1；dates[3]=2；dates[4]=3 → 触发；dates[5] 开盘卖
    assert sells[0]["ts"] == dates[5], (
        f"时间止损应在买入后第 3 个交易日收盘触发、次日开盘成交；实际 {sells[0]['ts']}")
