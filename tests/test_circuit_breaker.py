"""组合熔断测试（D 配置）：峰值回撤判定 + 单日一次语义。"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest

from aiq.signals.risk_rules import circuit_breaker_drawdown


def _cfg(thr: float = 0.10) -> dict:
    return {"risk_rules": {"circuit_breaker_drawdown": thr}}


# ---------------- 函数级：峰值回撤判定 ----------------

def test_cbd_empty_history_false(store):
    """无历史峰值（空库/首日）→ 不触发（安全默认）。"""
    assert circuit_breaker_drawdown(store, _cfg(), "2026-08-07", 950_000) is False


def test_cbd_drawdown_exceeds_threshold(store):
    """历史峰值 110 万，当前 95 万（-13.6%）→ 触发。"""
    store.execute(
        "INSERT INTO paper_equity(ts, cash, market_value, total_asset) "
        "VALUES('2026-08-05', 500000, 600000, 1100000)")
    assert circuit_breaker_drawdown(store, _cfg(), "2026-08-07", 950_000) is True


def test_cbd_within_threshold(store):
    """当前 100 万（-9.1% ≤ 10%）→ 不触发。"""
    store.execute(
        "INSERT INTO paper_equity(ts, cash, market_value, total_asset) "
        "VALUES('2026-08-05', 500000, 600000, 1100000)")
    assert circuit_breaker_drawdown(store, _cfg(), "2026-08-07", 1_000_000) is False


def test_cbd_same_day_rows_excluded(store):
    """当日结算行不参与峰值（WHERE ts<? 排除）——否则峰值被当日抬高，阈值失效。"""
    store.execute(
        "INSERT INTO paper_equity(ts, cash, market_value, total_asset) "
        "VALUES('2026-08-05', 500000, 600000, 1100000)")
    store.execute(
        "INSERT INTO paper_equity(ts, cash, market_value, total_asset) "
        "VALUES('2026-08-07', 500000, 600000, 2000000)")
    assert circuit_breaker_drawdown(store, _cfg(), "2026-08-07", 950_000) is True


def test_cbd_threshold_zero_disabled(store):
    """阈值 ≤0 → 关闭（0=关闭，配置即开关）。"""
    store.execute(
        "INSERT INTO paper_equity(ts, cash, market_value, total_asset) "
        "VALUES('2026-08-05', 500000, 600000, 1100000)")
    assert circuit_breaker_drawdown(store, _cfg(0), "2026-08-07", 950_000) is False
    assert circuit_breaker_drawdown(store, _cfg(-1), "2026-08-07", 950_000) is False


# ---------------- 单日一次语义 ----------------

def test_breaker_fired_today(store):
    """app_state 记录当日已触发 → True；无记录/昨日记录 → False（次日重新武装）。"""
    from aiq.pipeline.stages import _breaker_fired_today

    assert _breaker_fired_today(store, "2026-08-07") is False
    store.execute(
        "INSERT OR REPLACE INTO app_state(k,v) VALUES('circuit_breaker_date', '2026-08-07')")
    assert _breaker_fired_today(store, "2026-08-07") is True
    assert _breaker_fired_today(store, "2026-08-08") is False   # 次日重新武装


def _base_cfg() -> dict:
    return {
        "paper": {"account_name": "模拟盘", "initial_capital": 1_000_000},
        "backtest": {"commission_rate": 0.00025, "min_commission": 5.0,
                     "stamp_tax_rate": 0.0005, "transfer_fee_rate": 0.00001,
                     "slippage": 0.001},
        "risk_rules": {"circuit_breaker_drawdown": 0.10},
    }


def _seed_account_and_position(store, cfg: dict) -> None:
    """先建账户行再插持仓：fresh 库首次 PaperAccount._load 不读持仓（随后
    _persist_positions 会清空重建）——账户行存在后第二次构造才加载持仓。"""
    from aiq.paper.account import PaperAccount

    PaperAccount(store, cfg)
    store.execute(
        "INSERT INTO paper_position(symbol, qty, available_qty, avg_cost, last_price, "
        "realized_pnl) VALUES('600519', 100, 100, 10.0, 10.0, 0.0)")


def _paper_ctx(store, cycle_id: str, snapshot: pd.DataFrame, cfg: dict | None = None):
    from aiq.common.timezone import TZ
    from aiq.pipeline.stages import CycleContext, PaperStage

    cfg = cfg or _base_cfg()
    # tz-aware：PaperStage 非交易时段门用 ctx.now.strftime（naive 会回落当前墙钟）
    ctx = CycleContext(cfg=cfg, store=store, provider=None,
                       now=datetime(2026, 8, 7, 10, 0, tzinfo=TZ), cycle_id=cycle_id,
                       dry_run=False, force=True,
                       prog=lambda *a, **k: None)
    ctx.snapshot = snapshot
    ctx.active_recs = []
    return ctx, PaperStage()


def test_paper_stage_breaker_triggers_once_per_day(store):
    """PaperStage 集成：回撤超阈值 → 当日首周期减半（active_recs=半仓卖出）；
    第二周期 app_state 已有今日记录 → 不再触发（单日一次）。"""
    store.execute(
        "INSERT INTO paper_equity(ts, cash, market_value, total_asset) "
        "VALUES('2026-08-05', 500000, 600000, 1200000)")          # 峰值 120 万
    _seed_account_and_position(store, _base_cfg())
    snap = pd.DataFrame([{"symbol": "600519", "price": 9.5, "change_pct": -1.0,
                          "volume": 1e6}])

    # 第一周期：触发 → 半仓卖出 rec（target_qty=50），app_state 写入今日
    ctx1, stage = _paper_ctx(store, "cb-1", snap)
    stage.run(ctx1)
    sells = [r for r in ctx1.active_recs if r["action"] == "sell"]
    assert len(sells) == 1
    assert sells[0]["symbol"] == "600519"
    assert sells[0]["target_qty"] == 50
    assert sells[0]["final_score"] == 0.0
    assert any("熔断" in x for x in sells[0]["reasons"])
    row = store.query_one("SELECT v FROM app_state WHERE k='circuit_breaker_date'")
    assert row and row["v"] == "2026-08-07"

    # 第二周期（同日）：已触发 → 不再减半（active_recs 保持原样，无新增卖出）
    ctx2, stage2 = _paper_ctx(store, "cb-2", snap)
    ctx2.active_recs = []
    stage2.run(ctx2)
    assert all(r["action"] != "sell" for r in ctx2.active_recs)
    assert store.query_one(
        "SELECT v FROM app_state WHERE k='circuit_breaker_date'")["v"] == "2026-08-07"


def test_paper_stage_breaker_skips_when_no_drawdown(store):
    """回撤未超阈值 → 不触发、不写 app_state。"""
    store.execute(
        "INSERT INTO paper_equity(ts, cash, market_value, total_asset) "
        "VALUES('2026-08-05', 500000, 600000, 1200000)")
    _seed_account_and_position(store, _base_cfg())
    snap = pd.DataFrame([{"symbol": "600519", "price": 2000.0, "change_pct": 1.0,
                          "volume": 1e6}])                        # 总资产远超峰值
    ctx, stage = _paper_ctx(store, "cb-3", snap)
    stage.run(ctx)
    assert all(r["action"] != "sell" for r in ctx.active_recs)
    assert store.query_one(
        "SELECT v FROM app_state WHERE k='circuit_breaker_date'") is None
