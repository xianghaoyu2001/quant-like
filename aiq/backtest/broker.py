"""撮合层（回测与模拟盘共用）：T+1、整数股、涨跌停、停牌、费用、滑点。

成交时序规则：T 收盘产生信号 → T+1 开盘成交。撮合只用 T+1 开盘价与
T+1 的涨跌停/停牌状态，禁止引用未来数据。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from aiq.common.constants import is_star_market, lot_increment, lot_size


@dataclass
class Position:
    symbol: str
    qty: int = 0
    available_qty: int = 0      # T+1：当日买入不可卖
    avg_cost: float = 0.0
    realized_pnl: float = 0.0


@dataclass
class BrokerConfig:
    initial_capital: float = 1_000_000.0
    commission_rate: float = 0.00025
    min_commission: float = 5.0
    stamp_tax_rate: float = 0.0005
    transfer_fee_rate: float = 0.00001
    slippage: float = 0.001


@dataclass
class Trade:
    ts: str
    symbol: str
    side: str          # buy / sell
    price: float
    qty: int
    fee: float
    cash_after: float
    pnl: float | None = None


@dataclass
class BarInfo:
    open: float
    limit_up: float | None = None
    limit_down: float | None = None
    suspended: bool = False


def round_buy_qty(symbol: str, qty: float) -> int:
    """买入数量取整：科创板 200 股起步、其后 1 股递增；其余 100 股整数倍。"""
    if qty <= 0:
        return 0
    if is_star_market(symbol):
        q = max(200, int(qty))
        return q
    return int(qty // 100) * 100


def round_sell_qty(qty: int) -> int:
    """卖出数量取整（科创板可 1 股递增，其余 100 股）。"""
    if qty <= 0:
        return 0
    return qty


class BrokerAccount:
    def __init__(self, cfg: BrokerConfig):
        self.cfg = cfg
        self.cash = cfg.initial_capital
        self.positions: dict[str, Position] = {}
        self.trades: list[Trade] = []

    def _fee(self, price: float, qty: int, side: str) -> float:
        amount = price * qty
        comm = max(amount * self.cfg.commission_rate, self.cfg.min_commission)
        stamp = amount * self.cfg.stamp_tax_rate if side == "sell" else 0.0
        transfer = amount * self.cfg.transfer_fee_rate
        return comm + stamp + transfer

    def buy(self, ts: str, symbol: str, qty: float, bar: BarInfo) -> Trade | None:
        if bar.suspended:
            return None
        if bar.limit_up is not None and bar.open >= bar.limit_up - 1e-3:
            return None  # 一字涨停无法买入（含浮点/数据容差）
        qty = round_buy_qty(symbol, qty)
        if qty <= 0:
            return None
        fill = bar.open * (1 + self.cfg.slippage)
        if bar.limit_up is not None:
            fill = min(fill, bar.limit_up)
        fee = self._fee(fill, qty, "buy")
        cost = fill * qty + fee
        if cost > self.cash:
            # 部分成交：按资金能力缩量，逐档下调到买得起（含费用）
            qty = int(self.cash / fill) if fill > 0 else 0
            qty = round_buy_qty(symbol, qty)
            step = max(lot_increment(symbol), 1)
            while qty > 0:
                fee = self._fee(fill, qty, "buy")
                cost = fill * qty + fee
                if cost <= self.cash:
                    break
                qty = max(0, qty - step)
            # 不得低于最小买入单位（主板 100 / 科创板 200）；不足则放弃
            if qty < lot_size(symbol):
                return None
            fee = self._fee(fill, qty, "buy")
            cost = fill * qty + fee
        self.cash -= cost
        pos = self.positions.setdefault(symbol, Position(symbol=symbol))
        total_qty = pos.qty + qty
        pos.avg_cost = (pos.avg_cost * pos.qty + fill * qty) / total_qty if total_qty else 0.0
        pos.qty = total_qty
        # T+1：今日买入今日不可卖
        trade = Trade(ts=ts, symbol=symbol, side="buy", price=fill, qty=qty,
                      fee=fee, cash_after=self.cash)
        self.trades.append(trade)
        return trade

    def sell(self, ts: str, symbol: str, qty: int, bar: BarInfo) -> Trade | None:
        pos = self.positions.get(symbol)
        if pos is None or pos.available_qty <= 0:
            return None
        if bar.suspended:
            return None
        if bar.limit_down is not None and bar.open <= bar.limit_down + 1e-3:
            return None  # 一字跌停无法卖出（含浮点/数据容差）
        qty = min(qty, pos.available_qty)
        qty = round_sell_qty(qty)
        if qty <= 0:
            return None
        fill = bar.open * (1 - self.cfg.slippage)
        if bar.limit_down is not None:
            fill = max(fill, bar.limit_down)
        fee = self._fee(fill, qty, "sell")
        proceeds = fill * qty - fee
        pnl = (fill - pos.avg_cost) * qty - fee
        self.cash += proceeds
        pos.qty -= qty
        pos.available_qty -= qty
        pos.realized_pnl += pnl
        if pos.qty <= 0:
            self.positions.pop(symbol, None)
        trade = Trade(ts=ts, symbol=symbol, side="sell", price=fill, qty=qty,
                      fee=fee, cash_after=self.cash, pnl=pnl)
        self.trades.append(trade)
        return trade

    def next_day(self) -> None:
        """T+1 结算：昨日买入转为可卖。"""
        for pos in self.positions.values():
            pos.available_qty = pos.qty

    def market_value(self, prices: dict[str, float]) -> float:
        return sum(p.qty * prices.get(s, p.avg_cost) for s, p in self.positions.items())

    def total_asset(self, prices: dict[str, float]) -> float:
        return self.cash + self.market_value(prices)
