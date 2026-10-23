"""资金流口径标记 + 日更轮转（A 审计 P1-3，2026-10-23）。

锁定的契约：
1. `fund_flow_daily.source` 存在，且**每个写入点都显式标注**：新浪 `'sina'`（主力净额
   `r0_net+r1_net`）、同花顺 `'ths'`（总净额）。历史上两个口径混写过同一列且无任何
   标记 → 2026-09-14 起 `super_large_net` 覆盖率从 100% 掉到 0%，跨期断裂只能翻代码猜。
2. 新浪口径写入用 `COALESCE` **不擦掉**同花顺独有的 `turnover_rate`/`amount`。
3. 日更轮转：每天只碰 1/parts 市场，游标落在 `app_state`（跨进程、崩溃可续），
   5 天覆盖全市场；每批都回补最近若干交易日（否则"当天 1/5" 会让同一天出现混口径）。
4. 新浪 `daima` 前缀：920/83x/87x/430 → `bj`（旧实现当 `sh` → 331 只北交所静默失败）。
"""

from __future__ import annotations

import pandas as pd
import pytest

from aiq.data import incremental
from aiq.data.sentiment_sources import (FUND_FLOW_COLUMNS, FUND_FLOW_UPSERT_SQL,
                                        _sina_daima, fetch_fund_flow_sina)

DV = "v1"


# ---------------------------------------------------------------------------
# 1. 列与前缀
# ---------------------------------------------------------------------------
def test_schema_has_source_column(store):
    cols = {r[1] for r in store._conn.execute("PRAGMA table_info(fund_flow_daily)")}
    assert "source" in cols


def test_sina_daima_prefixes():
    assert _sina_daima("600519") == "sh600519"
    assert _sina_daima("000001") == "sz000001"
    assert _sina_daima("300750") == "sz300750"
    # 北交所（旧实现全部错成 sh）
    assert _sina_daima("920000") == "bj920000"
    assert _sina_daima("830799") == "bj830799"
    assert _sina_daima("871981") == "bj871981"
    assert _sina_daima("430047") == "bj430047"


def test_fund_flow_columns_contract():
    assert FUND_FLOW_COLUMNS == ["trade_date", "symbol", "main_net", "super_large_net",
                                 "large_net", "change_pct", "source"]
    # 写入 SQL 必须带 source，且对 turnover/amount 用 COALESCE 保护
    assert "source" in FUND_FLOW_UPSERT_SQL
    assert "COALESCE(excluded.turnover_rate" in FUND_FLOW_UPSERT_SQL
    assert "COALESCE(excluded.amount" in FUND_FLOW_UPSERT_SQL


# ---------------------------------------------------------------------------
# 2. 轮转
# ---------------------------------------------------------------------------
class _FakeSession:
    """拦截 requests，返回固定的新浪 JSON（不联网）。"""

    def __init__(self, rows_by_symbol: dict[str, list[dict]] | None = None):
        self.calls: list[str] = []
        self.rows_by_symbol = rows_by_symbol or {}

    def get(self, url, params=None, headers=None, timeout=None):
        daima = (params or {}).get("daima", "")
        self.calls.append(daima)
        rows = self.rows_by_symbol.get(daima, [
            {"opendate": "2026-10-22", "r0_net": "100", "r1_net": "50",
             "changeratio": "0.0125", "netamount": "150"},
        ])

        class _R:
            status_code = 200
            text = __import__("json").dumps(rows)
        return _R()


def _seed_instruments(store, n=10):
    rows = [(f"60000{i % 10}", f"股票{i}", "600", None, None, 0, "active")
            for i in range(n)]
    store.executemany(
        "INSERT OR REPLACE INTO instrument(symbol, name, board, list_date, delist_date, "
        "is_st, status) VALUES(?,?,?,?,?,?,?)", rows)
    return [r[0] for r in rows]


def test_rotate_touches_one_part_and_advances_cursor(store):
    syms = _seed_instruments(store, n=10)
    sess = _FakeSession()
    st = incremental.rotate_fund_flow_sina(
        store, "2026-10-22", parts=5, lookback_days=10, delay_s=0,
        symbols=syms, session=sess)
    assert st["part"] == 0
    assert st["symbols"] == 2                     # 10/5 = 2
    assert len(sess.calls) == 2                   # 只请求 1/5 市场
    assert st["rows"] == 2
    # 游标推进
    cur = store.query_one("SELECT v FROM app_state WHERE k='fund_flow_rotate_idx'")
    assert cur["v"] == "1"
    # 写入的行带 source='sina'，且 main_net = r0+r1 = 150
    row = store.query_one("SELECT * FROM fund_flow_daily WHERE symbol=? AND trade_date=?",
                          (syms[0], "2026-10-22"))
    assert row["source"] == "sina"
    assert row["main_net"] == pytest.approx(150.0)
    assert row["super_large_net"] == pytest.approx(100.0)
    assert row["large_net"] == pytest.approx(50.0)
    assert row["change_pct"] == pytest.approx(1.25)


def test_rotate_cycles_all_parts(store):
    syms = _seed_instruments(store, n=10)
    sess = _FakeSession()
    seen = []
    for _ in range(5):
        st = incremental.rotate_fund_flow_sina(
            store, "2026-10-22", parts=5, lookback_days=10, delay_s=0,
            symbols=syms, session=sess)
        seen.append(st["part"])
    assert seen == [0, 1, 2, 3, 4]
    cur = store.query_one("SELECT v FROM app_state WHERE k='fund_flow_rotate_idx'")
    assert cur["v"] == "0"                        # 5 天一轮回到 0
    # 5 轮把 10 只全写过 → 全库 source='sina'
    n = store.query_one("SELECT COUNT(*) n FROM fund_flow_daily WHERE source='sina'")["n"]
    assert n == 10


def test_rotate_preserves_ths_turnover(store):
    """新浪口径覆盖 main_net，但不得擦掉同花顺的 turnover_rate/amount。"""
    syms = _seed_instruments(store, n=5)
    store.executemany(
        "INSERT INTO fund_flow_daily(trade_date, symbol, main_net, super_large_net, "
        "large_net, change_pct, turnover_rate, amount, source) "
        "VALUES(?,?,?,?,?,?,?,?,'ths')",
        [("2026-10-22", s, 999.0, None, None, 1.0, 3.5, 1.2e8) for s in syms])
    sess = _FakeSession()
    incremental.rotate_fund_flow_sina(store, "2026-10-22", parts=1, lookback_days=10,
                                      delay_s=0, symbols=syms, session=sess)
    for s in syms:
        r = store.query_one("SELECT * FROM fund_flow_daily WHERE symbol=? AND trade_date=?",
                            (s, "2026-10-22"))
        assert r["source"] == "sina"           # 口径标记被新浪覆盖
        assert r["main_net"] == pytest.approx(150.0)   # 主力净额覆盖总净额
        assert r["turnover_rate"] == pytest.approx(3.5)  # 同花顺独有列被保住
        assert r["amount"] == pytest.approx(1.2e8)


def test_rotate_survives_failures(store, monkeypatch):
    syms = _seed_instruments(store, n=4)

    def _boom(*a, **kw):
        raise RuntimeError("network down")

    monkeypatch.setattr("aiq.data.sentiment_sources.fetch_fund_flow_sina", _boom)
    st = incremental.rotate_fund_flow_sina(store, "2026-10-22", parts=1, lookback_days=10,
                                           delay_s=0, symbols=syms)
    assert st["failed"] == 4 and st["rows"] == 0
    # 失败也要推进游标（否则一次故障会把轮转卡死在同一批）
    cur = store.query_one("SELECT v FROM app_state WHERE k='fund_flow_rotate_idx'")
    assert cur["v"] == "0"


# ---------------------------------------------------------------------------
# 3. 新浪解析
# ---------------------------------------------------------------------------
def test_fetch_fund_flow_sina_parses_rows():
    sess = _FakeSession({"sh600519": [
        {"opendate": "2026-10-22", "r0_net": "500.5", "r1_net": "100.5",
         "changeratio": "0.0067", "netamount": "601"},
        {"opendate": "2026-09-01", "r0_net": "1", "r1_net": "2",
         "changeratio": "0.1", "netamount": "3"},
    ]})
    df = fetch_fund_flow_sina("600519", "2026-10-01", session=sess)
    assert list(df.columns) == FUND_FLOW_COLUMNS
    assert len(df) == 1                           # start 之前的行被过滤
    row = df.iloc[0]
    assert row["main_net"] == pytest.approx(601.0)      # r0+r1
    assert row["super_large_net"] == pytest.approx(500.5)
    assert row["large_net"] == pytest.approx(100.5)
    assert row["change_pct"] == pytest.approx(0.67)     # changeratio × 100
    assert row["source"] == "sina"


def test_fetch_fund_flow_sina_empty():
    sess = _FakeSession({"sh600519": []})
    df = fetch_fund_flow_sina("600519", "2026-10-01", session=sess)
    assert df.empty and list(df.columns) == FUND_FLOW_COLUMNS


def test_fetch_fund_flow_ths_marks_source(monkeypatch):
    """同花顺即时接口写出的行必须标 source='ths'。"""
    from aiq.data import sentiment_sources as ss

    class _FakeAk:
        @staticmethod
        def stock_fund_flow_individual(symbol="即时"):
            return pd.DataFrame({
                "股票代码": ["600519", "000001"],
                "涨跌幅": ["1.5%", "-2.0%"],
                "净额": ["1.2亿", "-3000万"],
                "换手率": ["0.5%", "1.1%"],
                "成交额": ["10亿", "5亿"],
            })

    monkeypatch.setattr("aiq.data.sentiment_sources._retry",
                        lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setitem(__import__("sys").modules, "akshare", _FakeAk)
    df = ss.fetch_fund_flow()
    assert set(df["source"]) == {"ths"}
    assert df[df["symbol"] == "600519"]["main_net"].iloc[0] == pytest.approx(1.2e8)
