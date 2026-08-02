"""daily_bar 数据源列防混写测试（P0-6）。"""

from __future__ import annotations

import sqlite3

from aiq.data.sqlite_store import SqliteStore


def _bar_row(sym: str, date: str, close: float, **kw) -> dict:
    row = {"symbol": sym, "trade_date": date, "open": 10.0, "high": 10.5,
           "low": 9.5, "close": close, "volume": 1000, "amount": None,
           "limit_up": 11.0, "limit_down": 9.0, "suspended": 0}
    row.update(kw)
    return row


def test_same_source_overwrites(store):
    """同源（默认 eastmoney）写入正常更新。"""
    store.upsert_bars([_bar_row("600519", "2024-01-02", 10.0)], "v1")
    store.upsert_bars([_bar_row("600519", "2024-01-02", 11.0)], "v1")
    rows = store.query("SELECT close, source FROM daily_bar WHERE symbol='600519'")
    assert rows[0]["close"] == 11.0
    assert rows[0]["source"] == "eastmoney"


def test_cross_source_not_overwrite(store):
    """baostock 回填不覆盖东财数据（防混写），但可补缺失窗口。"""
    store.upsert_bars([_bar_row("600519", "2024-01-02", 10.0)], "v1", source="eastmoney")
    store.upsert_bars([_bar_row("600519", "2024-01-02", 12.0)], "v1", source="baostock")
    rows = store.query("SELECT close, source FROM daily_bar WHERE symbol='600519'")
    assert rows[0]["close"] == 10.0               # 异源不覆盖
    assert rows[0]["source"] == "eastmoney"
    store.upsert_bars([_bar_row("600519", "2024-01-03", 13.0)], "v1", source="baostock")
    rows = store.query(
        "SELECT trade_date, close FROM daily_bar WHERE symbol='600519' ORDER BY trade_date")
    assert len(rows) == 2                         # 缺失窗口正常补入


def test_legacy_db_migration(tmp_path):
    """旧库（无 source 列）启动时自动迁移补列。"""
    db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE daily_bar(symbol TEXT, trade_date TEXT, open REAL, close REAL, "
                 "data_version TEXT, PRIMARY KEY(symbol, trade_date, data_version))")
    conn.commit()
    conn.close()
    s = SqliteStore(db)
    cols = {r["name"] for r in s.query("PRAGMA table_info(daily_bar)")}
    assert "source" in cols


# ---------------- 事务（P3-1） ----------------

import pytest  # noqa: E402


def test_transaction_rollback(store):
    """异常时 ROLLBACK：事务内写入全部撤销。"""
    with pytest.raises(RuntimeError):
        with store.transaction():
            store.execute("INSERT INTO app_state(k, v) VALUES('t1', '1')")
            store.executemany("INSERT INTO app_state(k, v) VALUES(?, ?)",
                              [("t2", "2"), ("t3", "3")])
            raise RuntimeError("boom")
    assert store.query_one("SELECT v FROM app_state WHERE k='t1'") is None
    assert store.query_one("SELECT v FROM app_state WHERE k='t2'") is None


def test_transaction_commit(store):
    """正常退出 COMMIT：事务内写入全部生效。"""
    with store.transaction():
        store.execute("INSERT INTO app_state(k, v) VALUES('t1', '1')")
    assert store.query_one("SELECT v FROM app_state WHERE k='t1'")["v"] == "1"


def test_transaction_nested(store):
    """嵌套事务：内层异常回滚全部，外层正常提交生效。"""
    with pytest.raises(RuntimeError):
        with store.transaction():
            store.execute("INSERT INTO app_state(k, v) VALUES('a', '1')")
            with store.transaction():
                store.execute("INSERT INTO app_state(k, v) VALUES('b', '1')")
                raise RuntimeError("inner boom")
    assert store.query_one("SELECT v FROM app_state WHERE k='a'") is None
    assert store.query_one("SELECT v FROM app_state WHERE k='b'") is None
