"""模拟盘执行：把实时推荐按撮合规则记入虚拟账户。"""

from __future__ import annotations

import logging

import pandas as pd

from aiq.backtest.broker import BarInfo
from aiq.common.timezone import now
from aiq.paper.account import PaperAccount

logger = logging.getLogger(__name__)


def execute_recommendations(account: PaperAccount, recommendations: list[dict],
                            snapshot: pd.DataFrame, cycle_id: str,
                            bar_info: dict[str, BarInfo] | None = None) -> list[dict]:
    """按最新价 + 撮合约束执行推荐（模拟成交）。

    recommendations: [{symbol, action, target_qty, ref_price, ...}]
    snapshot: 当前快照（symbol, price）
    bar_info: {symbol: BarInfo} 含实时涨跌停/停牌约束（P0-5）；缺省退化为仅价格撮合。
    返回实际成交记录列表。
    """
    if snapshot is None or snapshot.empty:
        return []
    price_map = {str(r["symbol"]).zfill(6): float(r["price"]) for _, r in snapshot.iterrows()
                 if pd.notna(r.get("price"))}
    executed: list[dict] = []
    default_value = account.broker.cfg.initial_capital * 0.05  # 无目标数量时默认 5% 仓位
    # 2026-10-27（审计 P1）：成交顺序改为 **先卖后买**。
    # 旧实现按调用方列表顺序撮合（buys 在前，AggregateStage 按 final_score 降序），
    # 满仓换仓时新买入先抢剩余现金（往往只剩 ~5%）→ broker.buy 按现金缩量 →
    # 新仓只建成一小部分；随后卖出释放现金，但**本周期不会二次买入** →
    # 组合长期偏空（生产实测 main 轨平均资金利用率仅 21.3%）。
    # A 股卖出所得当日可用于买入，因此"先卖后买"才与券商会话一致。
    _ordered = ([r for r in recommendations if r.get("action") == "sell"]
                + [r for r in recommendations if r.get("action") != "sell"])
    for rec in _ordered:
        sym = str(rec["symbol"]).zfill(6)
        price = price_map.get(sym)
        if not price:
            logger.warning("模拟盘无 %s 报价，跳过", sym)
            continue
        bar = (bar_info or {}).get(sym) or BarInfo(open=price)
        # P：成交时间戳缺省回退当前时间（原为空串入库，排序/展示错乱）
        ts = str(rec.get("ts") or now().isoformat())
        try:
            if rec["action"] == "buy":
                tq = rec.get("target_qty")
                if tq is None:
                    tq = default_value / price
                # target_qty = 目标持仓：本次只买差额（防每周期重复买入，Codex P1）
                cur = account.broker.positions.get(sym)
                order_qty = max(0.0, float(tq) - (cur.qty if cur else 0))
                if order_qty <= 0:
                    continue
                trade = account.broker.buy(ts, sym, order_qty, bar)
            elif rec["action"] == "sell":
                # 清仓/部分卖出：target_qty 指定时按目标数量（熔断减半等），
                # 否则卖出当前全部可卖数量
                cur = account.broker.positions.get(sym)
                avail = cur.available_qty if cur else 0
                if avail <= 0:
                    continue
                tq = rec.get("target_qty")
                qty = avail if not tq else int(min(float(tq), avail))
                trade = account.broker.sell(ts, sym, qty, bar)
            else:
                continue
        except Exception as e:  # noqa: BLE001
            logger.warning("模拟盘成交失败 %s: %s", sym, e)
            continue
        if trade:
            account.record_trade(trade, cycle_id)
            executed.append(trade.__dict__)
    return executed
