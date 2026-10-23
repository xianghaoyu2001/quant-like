

def test_paper_position_pk_includes_profile(tmp_path):
    """**双轨持仓不得撞主键**（2026-10-24 生产事故回归锁）。

    旧 schema `paper_position(symbol TEXT PRIMARY KEY, ...)` 让两轨持有同一只股票时
    INSERT 冲突 → `_persist_positions` 事务整体回滚 → 持仓静默丢失
    （实证：成交已提交、现金已扣、paper_position 0 行）。
    这里直接验证：同一 symbol 的两条不同 profile 行可以共存。
    """
    from aiq.data.sqlite_store import SqliteStore

    store = SqliteStore(tmp_path / "t.db")
    cols = [c["name"] for c in store.query("PRAGMA table_info(paper_position)")]
    assert "profile" in cols
    pk = [c["name"] for c in store.query("PRAGMA table_info(paper_position)") if c["pk"]]
    assert "profile" in pk, f"主键必须含 profile，实际 {pk}"

    store.execute(
        "INSERT INTO paper_position(symbol, qty, available_qty, avg_cost, "
        "last_price, realized_pnl, buy_date, peak_price, profile) "
        "VALUES('600000', 100, 100, 10.0, 10.0, 0.0, '2026-10-23', 10.0, 'main')")
    # 同一 symbol 的另一条轨必须能插入（旧 schema 这里会 IntegrityError）
    store.execute(
        "INSERT INTO paper_position(symbol, qty, available_qty, avg_cost, "
        "last_price, realized_pnl, buy_date, peak_price, profile) "
        "VALUES('600000', 200, 200, 20.0, 20.0, 0.0, '2026-10-23', 20.0, 'star')")
    n = store.query_one("SELECT COUNT(*) n FROM paper_position")["n"]
    assert n == 2, f"两轨同 symbol 应共存，实际 {n} 行"
    store.close()


def test_position_archive_pk_includes_profile(tmp_path):
    """position_archive 同样需要 (symbol, profile) 主键。"""
    from aiq.data.sqlite_store import SqliteStore

    store = SqliteStore(tmp_path / "t.db")
    pk = [c["name"] for c in store.query("PRAGMA table_info(position_archive)") if c["pk"]]
    assert "profile" in pk, f"主键必须含 profile，实际 {pk}"
    store.close()


def test_two_profiles_same_symbol_both_persist(tmp_path):
    """端到端：两轨买同一只股票，**两行持仓都必须落库**（2026-10-24 P0 回归锁）。

    旧主键 (symbol) 下第二个轨的 INSERT 撞键 → `_persist_positions` 事务回滚 →
    持仓静默丢失、成交与现金却已提交。这里走真实 PaperAccount + broker.buy +
    record_trade 路径，断言两轨持仓共存。
    """
    from aiq.backtest.broker import BarInfo
    from aiq.data.sqlite_store import SqliteStore
    from aiq.paper.account import PaperAccount

    cfg = {
        "paper": {"initial_capital": 300000.0, "account_name": "测试盘"},
        "backtest": {"commission_rate": 0.0003, "min_commission": 5.0,
                     "stamp_tax_rate": 0.001, "transfer_fee_rate": 0.00001,
                     "slippage": 0.0},
    }
    store = SqliteStore(tmp_path / "t.db")
    bar = BarInfo(open=10.0)
    # 两轨初始资金不同（科创 30 万 / 主板 70 万）——否则现金相同是正常的，
    # 无法据此判断是否串账。
    for pf, init in (("star", 300000.0), ("main", 700000.0)):
        cfg["paper"]["initial_capital"] = init
        acct = PaperAccount(store, cfg, profile=pf)
        tr = acct.broker.buy("2026-10-23T10:00:00", "600000", 100, bar)
        assert tr is not None, f"{pf} 买入应成功"
        acct.record_trade(tr, f"cyc_{pf}")
        acct.mark_to_market({"600000": 10.0}, "2026-10-23T10:00:00")

    rows = store.query(
        "SELECT symbol, qty, profile FROM paper_position WHERE symbol='600000' "
        "ORDER BY profile")
    got = {(r["symbol"], r["profile"]) for r in rows}
    assert got == {("600000", "star"), ("600000", "main")}, (
        f"两轨同 symbol 必须各自落库，实际 {got}")
    # 两轨的账户也不能互相污染
    accs = {r["profile"]: r["cash"] for r in store.query(
        "SELECT profile, cash FROM paper_account WHERE profile IN ('star','main')")}
    assert accs.get("star") != accs.get("main"), f"两轨现金不得相同: {accs}"
    store.close()
