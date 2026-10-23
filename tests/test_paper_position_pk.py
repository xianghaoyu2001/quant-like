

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
