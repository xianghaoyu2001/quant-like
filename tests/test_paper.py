"""模拟盘 T+1 语义测试：settle 仅在日期变化时生效（30 分钟周期不缩短 T+1）。

调用顺序与 cycle.py 一致：settle → execute_recommendations(买入)。
"""

from __future__ import annotations

from aiq.backtest.broker import BarInfo
from aiq.paper.account import PaperAccount


def _account(store, capital: float = 1_000_000.0) -> PaperAccount:
    cfg = {
        "paper": {"account_name": "模拟盘", "initial_capital": capital},
        "backtest": {"commission_rate": 0.00025, "min_commission": 5.0,
                     "stamp_tax_rate": 0.0005, "transfer_fee_rate": 0.00001,
                     "slippage": 0.001},
    }
    return PaperAccount(store, cfg)


def test_settle_idempotent_same_day(store):
    """同日多次 settle 只生效一次：当日买入在当日后续周期仍不可卖。"""
    acc = _account(store)
    acc.settle("2024-01-02")                      # 当日首周期结算（空仓）
    acc.broker.buy("2024-01-02 09:35", "600519", 100, BarInfo(open=10.0))
    acc.settle("2024-01-02")                      # 同日第二周期：幂等跳过
    assert acc.broker.positions["600519"].available_qty == 0


def test_settle_cross_day(store):
    """跨日后结算生效：昨日买入今日可卖。"""
    acc = _account(store)
    acc.settle("2024-01-02")
    acc.broker.buy("2024-01-02 09:35", "600519", 100, BarInfo(open=10.0))
    acc.settle("2024-01-03")
    assert acc.broker.positions["600519"].available_qty == 100


def test_settle_state_restored_after_reload(store):
    """last_settle_date 持久化：重启进程后同日结算仍幂等、跨日生效。"""
    acc = _account(store)
    acc.settle("2024-01-02")
    trade = acc.broker.buy("2024-01-02 09:35", "600519", 100, BarInfo(open=10.0))
    acc.record_trade(trade, "c1")                 # 真实流程经 record_trade 持久化
    # 重新加载（模拟重启）：持仓与 last_settle_date 均从库恢复
    acc2 = _account(store)
    acc2.settle("2024-01-02")
    assert acc2.broker.positions["600519"].available_qty == 0
    acc2.settle("2024-01-03")
    assert acc2.broker.positions["600519"].available_qty == 100


def test_mark_to_market_records_equity(store):
    """mark_to_market 写入 paper_equity 历史（P2-2 净值曲线数据源）。"""
    acc = _account(store)
    acc.settle("2024-01-02")
    trade = acc.broker.buy("2024-01-02 09:35", "600519", 100, BarInfo(open=10.0))
    acc.record_trade(trade, "c1")
    snap = acc.mark_to_market({"600519": 11.0}, "2024-01-02 15:05")
    rows = store.query("SELECT * FROM paper_equity ORDER BY ts")
    assert len(rows) == 1
    assert rows[0]["total_asset"] == snap.total_asset
    assert rows[0]["market_value"] == 100 * 11.0
    # 第二次标记追加一行
    acc.mark_to_market({"600519": 12.0}, "2024-01-03 15:05")
    assert len(store.query("SELECT * FROM paper_equity")) == 2
