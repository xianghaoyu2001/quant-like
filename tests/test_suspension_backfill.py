"""停牌/涨跌停参考价回填回归（A 审计 P0-1 / P1-1 / P1-2，2026-10-23）。

锁定的契约：
1. `price_limit_ratio` 四档齐全且**顺序即规则**：科创板/创业板 20%（ST 不下调）、
   北交所 30%（ST 也不下调）、主板 ST 5%、其余 10%。
2. 停牌判定只有一个口径：`incremental.derive_suspended_series`（pandas）
   与 `scripts/backfill_suspension.SUSPEND_PREDICATE`（SQL）逐格等价。
3. 回填脚本**只补不覆盖**：已有 `suspended=1` 不被清 0、已有 `limit_up/down`
   不被改写（COALESCE 语义）；范围外行一律不动。
4. 涨跌停参考价必须 bracket 当日 [low, high]，被证伪 → 保持 NULL。
"""

from __future__ import annotations

import math

import pytest

from aiq.common.constants import is_bse_market, price_limit_ratio
from aiq.data.incremental import derive_suspended_series
from scripts.backfill_suspension import (SUSPEND_PREDICATE, backfill_limits,
                                         backfill_suspended, derive_limit_prices,
                                         open_ro, scan_limits, scan_suspension)

DV = "v1"


# ---------------------------------------------------------------------------
# 1. 档位表
# ---------------------------------------------------------------------------
def test_limit_ratio_bse_tier_30pct():
    """北交所 430/83x/87x/920 → 30%（A 审计 P0-1：原实现全落 10% 兜底）。"""
    for sym in ("920000", "920023", "830799", "831010", "870204", "871981", "430047"):
        assert price_limit_ratio(sym) == 0.30, sym
        assert is_bse_market(sym), sym


def test_limit_ratio_bse_st_not_reduced():
    """北交所 ST 不减档（北交所无 ST 差异化涨跌幅）→ 仍 30%。"""
    for sym in ("920023", "920090", "920575"):
        assert price_limit_ratio(sym, is_st=True) == 0.30, sym


def test_limit_ratio_star_chinext_st_20pct():
    """科创板/创业板 ST 维持 20%（现行规则：这两板 ST 不下调）。"""
    assert price_limit_ratio("688981") == 0.20
    assert price_limit_ratio("688981", is_st=True) == 0.20
    assert price_limit_ratio("300750") == 0.20
    assert price_limit_ratio("301001", is_st=True) == 0.20


def test_limit_ratio_main_board_5_10pct():
    assert price_limit_ratio("600519") == 0.10
    assert price_limit_ratio("600519", is_st=True) == 0.05
    assert price_limit_ratio("000001") == 0.10
    assert price_limit_ratio("000001", is_st=True) == 0.05
    # 未知前缀兜底 10%（不因缺档抛错）
    assert price_limit_ratio("999999") == 0.10


def test_limit_ratio_unknown_prefix_not_bse():
    assert not is_bse_market("688981")
    assert not is_bse_market("600519")
    assert not is_bse_market("300750")


# ---------------------------------------------------------------------------
# 2. 停牌规则：pandas 与 SQL 逐格等价
# ---------------------------------------------------------------------------
GRID = [
    # (volume, open, close, expect)
    (0.0, 10.0, 10.0, True),        # 无量同价 —— 真停牌特征
    (0, 10.0, 10.0, True),
    (None, 10.0, 10.0, True),       # 无量（源缺列）
    (math.nan, 10.0, 10.0, True),
    (1e6, 10.0, 10.0, False),       # 有量同价 —— 不是停牌
    (0.0, 10.0, 10.1, False),       # 无量不同价 —— 不是停牌
    (1e6, 10.0, 10.1, False),
    (0.0, None, None, False),       # 价格缺失不可证伪 → 不标
    (None, None, 10.0, False),
    (0.0, 0.0, 0.0, True),          # 全 0（已被 _drop_polluted 清掉的残留）
]


def test_suspension_rule_pandas():
    got = derive_suspended_series(
        [g[0] for g in GRID], [g[1] for g in GRID], [g[2] for g in GRID]).tolist()
    assert got == [int(g[3]) for g in GRID]


def test_suspension_rule_sql_matches_pandas(store):
    """同一网格喂给 SQL 谓词，结果必须与 pandas 完全一致（口径唯一）。"""
    rows = []
    for i, (vol, o, c, _) in enumerate(GRID):
        rows.append({"symbol": f"60000{i}", "trade_date": "2026-01-05",
                     "open": o, "high": (c or 0) * 1.01, "low": (c or 0) * 0.99,
                     "close": c, "volume": vol, "amount": None,
                     "limit_up": None, "limit_down": None, "suspended": 0})
    store.upsert_bars(rows, DV)
    con = open_ro(store.db_path)
    try:
        sql_map = {r["symbol"]: int(r["susp"] or 0) for r in con.execute(
            f"SELECT symbol, ({SUSPEND_PREDICATE}) AS susp FROM daily_bar "
            f"WHERE data_version=?", (DV,))}
    finally:
        con.close()
    pd_map = {f"60000{i}": int(g[3]) for i, g in enumerate(GRID)}
    assert sql_map == pd_map


# ---------------------------------------------------------------------------
# 3. 参考价推导
# ---------------------------------------------------------------------------
def test_derive_limit_bse_30pct():
    row = {"symbol": "920000", "prev": 10.0, "high": 12.9, "low": 8.0}
    lu, ld = derive_limit_prices(row, is_st=False)
    assert lu == 13.0 and ld == 7.0          # ±30%
    # 北交所 ST 同样是 30%
    assert derive_limit_prices(row, is_st=True) == (13.0, 7.0)


def test_derive_limit_main_board_and_st():
    row = {"symbol": "600519", "prev": 100.0, "high": 110.0, "low": 90.0}
    assert derive_limit_prices(row, is_st=False) == (110.0, 90.0)
    # ST 5% 档：参考价 105/95；当日 high=110 已越界 → 参考价被证伪，保持 NULL
    assert derive_limit_prices(row, is_st=True) == (None, None)
    # 落在 ST 带宽内的正常行才回填
    st_row = {"symbol": "600519", "prev": 100.0, "high": 104.5, "low": 95.5}
    assert derive_limit_prices(st_row, is_st=True) == (105.0, 95.0)


def test_derive_limit_bracket_rejects_falsified_reference():
    """当日 high 超出推导涨停参考 → 参考价可证伪，保持 NULL。"""
    row = {"symbol": "600519", "prev": 100.0, "high": 130.0, "low": 90.0}
    assert derive_limit_prices(row, is_st=False) == (None, None)
    row2 = {"symbol": "600519", "prev": 100.0, "high": 110.0, "low": 80.0}
    assert derive_limit_prices(row2, is_st=False) == (None, None)


def test_derive_limit_missing_prev():
    assert derive_limit_prices({"symbol": "600519", "prev": None,
                                "high": 10.0, "low": 9.0}, is_st=False) == (None, None)
    assert derive_limit_prices({"symbol": "600519", "prev": 0.0,
                                "high": 10.0, "low": 9.0}, is_st=False) == (None, None)


# ---------------------------------------------------------------------------
# 4. 回填行为：只补不覆盖 + 幂等 + 备份
# ---------------------------------------------------------------------------
def _seed(store):
    rows = [
        # 真停牌候选（无量同价）
        {"symbol": "002731", "trade_date": "2026-10-09", "open": 0.77, "high": 0.77,
         "low": 0.77, "close": 0.77, "volume": 0.0, "amount": None,
         "limit_up": None, "limit_down": None, "suspended": 0},
        {"symbol": "002731", "trade_date": "2026-10-10", "open": 0.77, "high": 0.77,
         "low": 0.77, "close": 0.77, "volume": 0.0, "amount": None,
         "limit_up": None, "limit_down": None, "suspended": 0},
        # 正常交易日（有量、涨跌停已存在且正确）
        {"symbol": "600519", "trade_date": "2026-10-09", "open": 100.0, "high": 110.0,
         "low": 99.0, "close": 105.0, "volume": 1e6, "amount": 1e8,
         "limit_up": 110.0, "limit_down": 90.0, "suspended": 0},
        # 正常交易日但参考价缺失
        {"symbol": "600519", "trade_date": "2026-10-10", "open": 105.0, "high": 115.5,
         "low": 104.0, "close": 110.0, "volume": 1e6, "amount": 1e8,
         "limit_up": None, "limit_down": None, "suspended": 0},
    ]
    store.upsert_bars(rows, DV)


def test_backfill_suspended_marks_only_candidates(store):
    _seed(store)
    before = store.query("SELECT COUNT(*) n FROM daily_bar WHERE suspended=1")[0]["n"]
    assert before == 0
    out = backfill_suspended(store.db_path, DV, dry_run=False, backup=True, log=lambda *a: None)
    assert out["updated"] == 2
    assert out["backup_table"]
    row = store.query("SELECT symbol, trade_date, suspended FROM daily_bar "
                      "WHERE suspended=1 ORDER BY trade_date")
    assert [(r["symbol"], r["trade_date"]) for r in row] == [
        ("002731", "2026-10-09"), ("002731", "2026-10-10")]
    # 非候选行不受影响
    other = store.query_one("SELECT suspended FROM daily_bar WHERE symbol='600519' "
                            "AND trade_date='2026-10-10'")
    assert other["suspended"] == 0
    # 备份表留存原值（用于回滚）
    bak = store.query(f"SELECT COUNT(*) n FROM {out['backup_table']}")[0]["n"]
    assert bak == 2


def test_backfill_suspended_idempotent_and_never_clears(store):
    _seed(store)
    backfill_suspended(store.db_path, DV, backup=False, log=lambda *a: None)
    out2 = backfill_suspended(store.db_path, DV, backup=False, log=lambda *a: None)
    assert out2["updated"] == 0            # 幂等：第二次没有可改的行
    # 手工把一行标为停牌、但该行属于"非候选"（有量同价）→ 回填不得清 0
    store.execute("UPDATE daily_bar SET suspended=1 WHERE symbol='600519' "
                  "AND trade_date='2026-10-09'")
    backfill_suspended(store.db_path, DV, backup=False, log=lambda *a: None)
    still = store.query_one("SELECT suspended FROM daily_bar WHERE symbol='600519' "
                            "AND trade_date='2026-10-09'")
    assert still["suspended"] == 1


def test_backfill_suspended_dry_run_writes_nothing(store):
    _seed(store)
    out = backfill_suspended(store.db_path, DV, dry_run=True, log=lambda *a: None)
    assert out["updated"] == 0 and out["candidates"] == 2
    assert store.query("SELECT COUNT(*) n FROM daily_bar WHERE suspended=1")[0]["n"] == 0


def test_backfill_limits_fills_null_only(store):
    _seed(store)
    out = backfill_limits(store.db_path, DV, backup=True, log=lambda *a: None)
    assert out["updated"] >= 1
    # 600519 10-10：昨收 105（同为有量行）→ 涨停 115.5 / 跌停 94.5，且 bracket 通过
    r = store.query_one("SELECT limit_up, limit_down FROM daily_bar WHERE symbol='600519' "
                        "AND trade_date='2026-10-10'")
    assert r["limit_up"] == pytest.approx(115.5)
    assert r["limit_down"] == pytest.approx(94.5)
    # 已存在的参考价不被改写（10-09 原值 110/90 与推导一致，换个错值再跑一次）
    store.execute("UPDATE daily_bar SET limit_up=999.0 WHERE symbol='600519' "
                  "AND trade_date='2026-10-09'")
    backfill_limits(store.db_path, DV, backup=False, log=lambda *a: None)
    keep = store.query_one("SELECT limit_up FROM daily_bar WHERE symbol='600519' "
                           "AND trade_date='2026-10-09'")
    assert keep["limit_up"] == 999.0       # COALESCE：永不被覆盖


def test_backfill_limits_bse_uses_30pct(store):
    rows = [
        {"symbol": "920000", "trade_date": "2026-10-09", "open": 10.0, "high": 12.9,
         "low": 7.1, "close": 10.0, "volume": 0.0, "amount": None,
         "limit_up": None, "limit_down": None, "suspended": 0},
        {"symbol": "920000", "trade_date": "2026-10-10", "open": 12.0, "high": 12.9,
         "low": 7.1, "close": 12.0, "volume": 1e6, "amount": 1e7,
         "limit_up": None, "limit_down": None, "suspended": 0},
    ]
    store.upsert_bars(rows, DV)
    backfill_limits(store.db_path, DV, backup=False, log=lambda *a: None)
    r = store.query_one("SELECT limit_up, limit_down FROM daily_bar WHERE symbol='920000' "
                        "AND trade_date='2026-10-10'")
    assert r["limit_up"] == pytest.approx(13.0)   # 昨收 10 × 1.30
    assert r["limit_down"] == pytest.approx(7.0)


def test_fix_bse_overwrites_wrong_10pct(store):
    """`--fix-bse` 语义：把历史按 10% 落库的北交所参考价重写为 30%。"""
    rows = [
        # 第 1 行无昨收 → 保持原值
        {"symbol": "920000", "trade_date": "2026-10-09", "open": 10.0, "high": 10.0,
         "low": 10.0, "close": 10.0, "volume": 1e6, "amount": None,
         "limit_up": 11.0, "limit_down": 9.0, "suspended": 0},       # 旧的 10% 错值
        {"symbol": "920000", "trade_date": "2026-10-10", "open": 12.0, "high": 12.9,
         "low": 10.1, "close": 12.0, "volume": 1e6, "amount": 1e7,
         "limit_up": 11.0, "limit_down": 9.0, "suspended": 0},       # 旧的 10% 错值
    ]
    store.upsert_bars(rows, DV)
    out = backfill_limits(store.db_path, DV, backup=True, symbols=["920000"],
                          overwrite=True, tag="bse", log=lambda *a: None)
    assert out["updated"] >= 1
    r = store.query_one("SELECT limit_up, limit_down FROM daily_bar WHERE symbol='920000' "
                        "AND trade_date='2026-10-10'")
    assert r["limit_up"] == pytest.approx(13.0)    # 10 × 1.30（覆盖了 11.0）
    assert r["limit_down"] == pytest.approx(7.0)
    # 第一行没有昨收 → 保留原值（不被清成 NULL）
    r0 = store.query_one("SELECT limit_up FROM daily_bar WHERE symbol='920000' "
                         "AND trade_date='2026-10-09'")
    assert r0["limit_up"] == pytest.approx(11.0)
    # 备份表留存了被覆盖前的旧值
    assert out["backup_table"]
    bak = store.query(f"SELECT limit_up FROM {out['backup_table']} ORDER BY rid")
    assert [b["limit_up"] for b in bak] == [11.0]


def test_scan_limits_counts(store):
    _seed(store)
    con = open_ro(store.db_path)
    try:
        st = scan_limits(con, DV)
        st_susp = scan_suspension(con, DV)
    finally:
        con.close()
    assert st["candidates"] == 3          # 002731 ×2 + 600519 10-10
    assert st["limit_up_null"] == 3
    assert st["symbols"] == 2
    assert st_susp["candidates"] == 2 and st_susp["symbols"] == 1
