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


# ---------------------------------------------------------------------------
# P0-4（2026-10-25 审查）：分轨账户的 settle 幂等键
# ---------------------------------------------------------------------------
def _account_pf(store, profile: str, capital: float = 300_000.0):
    cfg = {
        "paper": {"account_name": f"模拟盘-{profile}", "initial_capital": capital},
        "backtest": {"commission_rate": 0.00025, "min_commission": 5.0,
                     "stamp_tax_rate": 0.0005, "transfer_fee_rate": 0.00001,
                     "slippage": 0.001},
    }
    return PaperAccount(store, cfg, profile=profile)


def test_settle_profile_key_read_matches_write(store):
    """**分轨账户的结算幂等键读写必须一致**（P0-4 回归锁）。

    旧实现 `_load_last_settle` 读裸键 `paper_last_settle`，而 `settle()` 写
    `paper_last_settle:<profile>` → 读永远 miss → 每个周期都重新结算 →
    **当日买入 30 分钟后即可卖，T+1 系统性失效**（审查以白盒复现证实）。
    此用例直接锁住"同日重建账户 + 再 settle 不得解锁持仓"。
    """
    acc = _account_pf(store, "star")
    acc.settle("2024-01-02")                       # 当日首周期（空仓）
    trade = acc.broker.buy("2024-01-02 09:35", "688001", 200, BarInfo(open=10.0))
    acc.record_trade(trade, "c1")

    # 模拟下一个周期：PaperAccount 每周期新建（真实 PaperStage 就是这样）
    acc2 = _account_pf(store, "star")
    acc2.settle("2024-01-02")
    pos = acc2.broker.positions.get("688001")
    assert pos is not None, "持仓未从库恢复"
    assert pos.available_qty == 0, (
        f"同日再结算后 available 变成 {pos.available_qty} → T+1 失效（P0-4 复发）")

    # 跨日才应解锁
    acc2.settle("2024-01-03")
    assert acc2.broker.positions["688001"].available_qty == 200


def test_settle_tracks_are_isolated(store):
    """两轨的结算日互不影响（同一 store、不同 profile）。"""
    star = _account_pf(store, "star")
    main = _account_pf(store, "main", capital=700_000.0)
    star.settle("2024-01-02")
    main.settle("2024-01-02")
    t = star.broker.buy("2024-01-02 10:00", "688001", 100, BarInfo(open=10.0))
    star.record_trade(t, "c1")
    # 只推进 main 的结算日，star 仍应为"已结算过 01-02"
    main.settle("2024-01-03")
    acc = _account_pf(store, "star")
    acc.settle("2024-01-02")
    assert acc.broker.positions["688001"].available_qty == 0, "star 被 main 的结算带走"
