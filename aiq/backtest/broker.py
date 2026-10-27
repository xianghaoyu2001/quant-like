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
    avg_cost: float = 0.0       # 成交价加权平均（**不含**买入费用，费用另记 buy_fee）
    realized_pnl: float = 0.0
    # D18（t3 审计 §0-15 / §4.4）：**累计买入费用**（佣金+过户费，按成交笔累加）。
    # 旧实现卖出的 pnl=(fill-avg_cost)*qty-fee_sell 完全漏掉买入费 → win_rate /
    # profit_factor / avg_pnl 系统性轻微高估（约 +0.03%/笔）。费用不并入 avg_cost
    # （保住"成本价"语义与持仓展示口径），卖出时按卖出比例分摊扣除。
    # 兼容：从 DB 恢复的持仓（paper/account.py）schema 无该列 → 默认 0，仅影响
    # 跨进程继承持仓的那一笔 pnl（历史费用无法回溯）。
    buy_fee: float = 0.0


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


def round_sell_qty(symbol: str, qty: int) -> int:
    """卖出数量取整（D17，t3 审计 §0-15 / §4.4）。

    旧实现**原样返回** → 部分减仓可产生非 100 股卖单。A 股卖出委托必须是
    100 股整数倍（零股只能一次性整笔卖出），实盘券商直接拒单；而回测/模拟盘
    却能成交 → 回测卖出腿比实盘更"自由"，换手与收益被系统性高估。
    规则：
      * 科创板（688/689）：1 股递增（最低 200 股买入、卖出可 1 股），原样返回；
      * 其他板块：向下取整到 100 股整数倍；请求量不足 100 股时返回原值
        （零股一次性全卖——A 股不允许把零股拆单卖）。
    注：全仓卖出（请求量覆盖全部可卖）时 broker.sell 会再放行零股余额，
    避免历史零股永远卖不掉（见 BrokerAccount.sell）。
    """
    if qty <= 0:
        return 0
    q = int(qty)
    if is_star_market(symbol):
        return q
    if q < 100:
        return q
    return (q // 100) * 100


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
        # D18：买入费用累计到持仓（avg_cost 只记成交价，费用在卖出时按比例扣除，
        # 使实现盈亏 = 真正净盈亏，而非"漏掉买费"的乐观值）。
        pos.buy_fee += fee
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
        # D17：A 股卖出须为 100 股整数倍（科创板 1 股递增；零股只能整笔卖出）。
        # 先记"是否全仓卖出"，全仓时放行零股余额，避免零股永远卖不掉。
        _close_all = qty >= pos.available_qty
        qty = round_sell_qty(symbol, qty)
        if _close_all and qty < pos.available_qty:
            qty = pos.available_qty
        if qty <= 0:
            return None
        fill = bar.open * (1 - self.cfg.slippage)
        if bar.limit_down is not None:
            fill = max(fill, bar.limit_down)
        fee = self._fee(fill, qty, "sell")
        proceeds = fill * qty - fee
        # D18：按卖出比例分摊该持仓累计的买入费用；实现盈亏必须是净盈亏。
        _buy_fee_alloc = (pos.buy_fee * qty / pos.qty) if pos.qty > 0 else 0.0
        pnl = (fill - pos.avg_cost) * qty - fee - _buy_fee_alloc
        self.cash += proceeds
        pos.qty -= qty
        pos.available_qty -= qty
        pos.buy_fee = max(0.0, pos.buy_fee - _buy_fee_alloc)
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
