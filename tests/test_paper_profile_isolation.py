# -*- coding: utf-8 -*-
"""回归测试：板块双轨的两个 PaperAccount 必须完全隔离（2026-10-23 生产事故）。

事故经过：`account.py` 的 `_persist_positions / _save_account / record_trade /
mark_to_market` 四个方法漏改（只改了 `__init__` / `_load`），实盘出现：
- 科创板 2 只持仓被主板账户的"全表重写"删掉；
- 主板把 cash 写进 `WHERE id=1`（科创板那行）→ 科创现金 300,000 变成 452,062；
- `paper_trade/paper_position.profile` 全 NULL、`paper_equity` 记成 legacy。

这组用例锁定四个不变量：
1. 两轨持仓互不删除（表内按 profile 分区重写）
2. 两轨现金互不覆盖（按 profile 更新账户行）
3. 成交与权益行都带正确的 profile
4. legacy 单轨模式仍与改造前一致（可回滚）
"""
from __future__ import annotations

import pytest

from aiq.data.sqlite_store import SqliteStore
from aiq.paper.account import PaperAccount


def _cfg(capital: float = 300_000.0) -> dict:
    return {
        "paper": {"initial_capital": capital, "account_name": "模拟盘"},
        "backtest": {
            "commission_rate": 0.00025, "min_commission": 5.0,
            "stamp_tax_rate": 0.0005, "transfer_fee_rate": 0.00001,
            "slippage": 0.001,
        },
    }


def _migrated_store(tmp_path) -> SqliteStore:
    """等价于迁移后的生产库：给默认 schema 加 profile 列、重建 paper_equity 主键。

    注意不能只写 `CREATE TABLE IF NOT EXISTS`——`SqliteStore.__init__` 已按默认
    schema 建好表，IF NOT EXISTS 会静默变成空操作（本测试第一版就踩了这个坑，
    导致测试实际跑在"无 profile 列"的单轨库上，看起来像代码 bug）。
    """
    store = SqliteStore(tmp_path / "paper.db")
    for t in ("paper_account", "paper_position", "paper_trade", "paper_equity"):
        cols = [r["name"] for r in store.query(f'PRAGMA table_info("{t}")')]
        if "profile" not in cols:
            store.execute(f'ALTER TABLE "{t}" ADD COLUMN profile TEXT')
    pk = [r["name"] for r in store.query('PRAGMA table_info("paper_equity")') if r["pk"]]
    if pk == ["ts"]:
        store.execute("ALTER TABLE paper_equity RENAME TO _pe_old")
        store.execute(
            "CREATE TABLE paper_equity (ts TEXT NOT NULL, cash REAL, market_value REAL, "
            "total_asset REAL, profile TEXT NOT NULL DEFAULT 'legacy', "
            "PRIMARY KEY(ts, profile))")
        store.execute(
            "INSERT INTO paper_equity(ts,cash,market_value,total_asset,profile) "
            "SELECT ts,cash,market_value,total_asset,COALESCE(profile,'legacy') FROM _pe_old")
        store.execute("DROP TABLE _pe_old")
    for t in ("paper_account", "paper_position", "paper_trade", "paper_equity"):
        store.execute(f'DELETE FROM "{t}"')
    return store


class _Trade:
    def __init__(self, ts, symbol, side, price, qty, fee=5.0, cash_after=0.0, pnl=None):
        self.ts, self.symbol, self.side = ts, symbol, side
        self.price, self.qty, self.fee = price, qty, fee
        self.cash_after, self.pnl = cash_after, pnl


def test_two_tracks_are_isolated(tmp_path):
    """核心回归：一轨的持仓重写不得抹掉另一轨；账户行按 profile 更新。"""
    store = _migrated_store(tmp_path)

    # 每轨各自的 cfg（生产上由 aiq.profiles.profile_cfg 合并 profiles.*.paper）
    star = PaperAccount(store, _cfg(capital=300_000.0), profile="star")
    main = PaperAccount(store, _cfg(capital=700_000.0), profile="main")
    assert star.broker.cash == pytest.approx(300_000.0)
    assert main.broker.cash == pytest.approx(700_000.0)

    # 两轨各买一只（模拟 execute_recommendations 的写入顺序）
    star.broker.execute_buy("688001", 100, 10.0) if hasattr(
        star.broker, "execute_buy") else None
    # 直接用 broker 的公开方法不可知，改为构造成交 + record_trade 驱动持久化
    from aiq.backtest.broker import Position
    star.broker.positions["688001"] = Position(
        symbol="688001", qty=100, available_qty=100, avg_cost=10.0, realized_pnl=0.0)
    star.broker.cash -= 1000.0
    star.record_trade(_Trade("2026-10-23T09:35:00", "688001", "buy", 10.0, 100),
                      "cyc_a")

    main.broker.positions["600000"] = Position(
        symbol="600000", qty=200, available_qty=200, avg_cost=5.0, realized_pnl=0.0)
    main.broker.cash -= 1000.0
    main.record_trade(_Trade("2026-10-23T09:35:00", "600000", "buy", 5.0, 200),
                      "cyc_a")

    # ① 两轨持仓都在，且 profile 正确
    pos = {r["symbol"]: r["profile"]
           for r in store.query("SELECT symbol, profile FROM paper_position")}
    assert pos == {"688001": "star", "600000": "main"}, f"持仓被串写: {pos}"

    # ② 成交行带 profile
    tr = [(r["symbol"], r["profile"]) for r in store.query(
        "SELECT symbol, profile FROM paper_trade ORDER BY trade_id")]
    assert ("688001", "star") in tr and ("600000", "main") in tr, tr

    # ③ 权益行按 (ts, profile) 各写一行、带 profile；现金在 mark_to_market 落库
    #    （record_trade 只持久化持仓+成交，账户现金由 _save_account 写——这是原设计）
    star.mark_to_market({"688001": 10.5}, "2026-10-23T09:35:00")
    main.mark_to_market({"600000": 5.2}, "2026-10-23T09:35:00")

    acc = {r["profile"]: r["cash"]
           for r in store.query("SELECT profile, cash FROM paper_account")}
    assert acc["star"] == pytest.approx(299_000.0), f"科创现金被串写: {acc}"
    assert acc["main"] == pytest.approx(699_000.0), f"主板现金被串写: {acc}"

    eq = [(r["profile"], round(r["total_asset"], 2)) for r in store.query(
        "SELECT profile, total_asset FROM paper_equity ORDER BY profile")]
    assert len(eq) == 2, f"两条权益应并存（PK 必须含 profile）: {eq}"
    assert {p for p, _ in eq} == {"star", "main"}, eq


def test_legacy_mode_still_works(tmp_path):
    """legacy 单轨必须与改造前一致（无 profile 列时也能跑）。"""
    store = SqliteStore(tmp_path / "legacy.db")
    for ddl in (
        "CREATE TABLE IF NOT EXISTS paper_account (id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "name TEXT, cash REAL, market_value REAL, total_asset REAL, updated_at TEXT)",
        "CREATE TABLE IF NOT EXISTS paper_position (symbol TEXT PRIMARY KEY, qty INTEGER, "
        "available_qty INTEGER, avg_cost REAL, last_price REAL, realized_pnl REAL, "
        "buy_date TEXT, peak_price REAL)",
        "CREATE TABLE IF NOT EXISTS paper_trade (trade_id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "ts TEXT, symbol TEXT, side TEXT, price REAL, qty INTEGER, fee REAL, "
        "cash_after REAL, realized_pnl REAL, cycle_id TEXT)",
        "CREATE TABLE IF NOT EXISTS paper_equity (ts TEXT NOT NULL, cash REAL, "
        "market_value REAL, total_asset REAL, PRIMARY KEY(ts))",
        "CREATE TABLE IF NOT EXISTS app_state (k TEXT PRIMARY KEY, v TEXT)",
    ):
        store.execute(ddl)
    acct = PaperAccount(store, _cfg(), profile="legacy")
    assert acct._has_profile_col is False
    assert acct.broker.cash == pytest.approx(300_000.0)
    assert acct._state_key("paper_last_settle") == "paper_last_settle"
    detail = acct.mark_to_market({}, "2026-10-23T09:35:00")
    assert detail.total_asset == pytest.approx(300_000.0)
    assert store.query("SELECT COUNT(*) c FROM paper_equity")[0]["c"] == 1
