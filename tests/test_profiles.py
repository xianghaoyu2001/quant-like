# -*- coding: utf-8 -*-
"""板块双轨（profile）回归测试——2026-10-22。

锁定 5 条不变量：
1. 未配置 profiles → legacy 单轨，行为与改造前一致（可回滚）
2. 轨是代码前缀的互斥划分：并集完整、轨间不相交
3. 轨配置深合并：profiles.<name> 覆盖只影响该轨，不污染基础配置
4. 未命中前缀的代码（北交所 920 等）归入 main，不误入科创板
5. has_column 能在"还没迁移"的库上优雅降级
"""
from __future__ import annotations

import pytest

from aiq.profiles import (DEFAULT_PROFILES, LEGACY, filter_symbols, has_column,
                          is_legacy, profile_cfg, profile_names, profile_of_symbol,
                          profile_spec, split_universe, union_boards)

# ---------------------------------------------------------------- 测试配置

BASE = {
    "universe": {"boards": ["688", "689", "600", "000"]},
    "paper": {"initial_capital": 1_000_000.0, "account_name": "模拟盘"},
    "signals": {"top_k_recommend": 5, "board_pool_normalize": True,
                "max_star_frac": 0.3},
    "risk_rules": {"max_positions": 8, "stop_loss_pct": 0.08,
                   "ma_stop_period": 20, "time_stop_days": 30},
    "ml": {"label_h": 20},
}

TWO_TRACK = dict(
    BASE,
    profiles={
        "star": {"enabled": True, "label": "科创板", "boards": ["688", "689"],
                 "account_name": "模拟盘-科创", "initial_capital": 300_000.0,
                 "signals": {"top_k_recommend": 4, "max_star_frac": 0},
                 "risk_rules": {"max_positions": 4, "stop_loss_pct": 0.12,
                                "ma_stop_period": 10}},
        "main": {"enabled": True, "label": "普通A股",
                 "boards": ["600", "000", "300"],
                 "account_name": "模拟盘-主板", "initial_capital": 700_000.0,
                 "risk_rules": {"max_positions": 8}},
    },
)


# ---------------------------------------------------------------- 1. legacy
def test_legacy_when_no_profiles():
    assert is_legacy(BASE) is True
    assert profile_names(BASE) == [LEGACY]
    spec = profile_spec(BASE, LEGACY)
    assert spec["boards"] == ["688", "689", "600", "000"]
    # legacy 下配置不被任何轨覆盖
    cfg = profile_cfg(BASE, LEGACY)
    assert cfg["signals"]["top_k_recommend"] == 5
    assert cfg["signals"]["board_pool_normalize"] is True
    assert cfg["risk_rules"]["max_positions"] == 8
    assert cfg["paper"]["initial_capital"] == 1_000_000.0
    # 单轨：过滤不改变任何东西
    uni = ["688001", "600000", "000001"]
    assert filter_symbols(uni, BASE, LEGACY) == uni
    assert split_universe(uni, BASE) == {LEGACY: uni}


def test_legacy_flag_disables_all_tracks():
    """所有轨 enabled=false → 退回 legacy（回滚开关必须真的生效）。"""
    cfg = {"profiles": {"star": {"enabled": False}, "main": {"enabled": False}}}
    assert profile_names(cfg) == [LEGACY]


# ---------------------------------------------------------------- 2. 互斥划分
def test_track_partition_disjoint_and_complete():
    uni = ["688001", "689009", "600000", "601111", "000001", "300750", "920001"]
    buckets = split_universe(uni, TWO_TRACK)
    assert set(buckets) == {"star", "main"}
    flat = [s for v in buckets.values() for s in v]
    assert sorted(flat) == sorted(uni), "并集必须覆盖全部输入"
    assert not (set(buckets["star"]) & set(buckets["main"])), "轨间不得相交"
    assert buckets["star"] == ["688001", "689009"]


def test_union_boards_merges_tracks():
    boards = union_boards(TWO_TRACK)
    assert boards[:2] == ["688", "689"]
    assert set(boards) == {"688", "689", "600", "000", "300"}
    assert len(boards) == len(set(boards)), "并集需去重"


def test_unmatched_prefix_goes_to_main():
    """北交所 920 等未声明前缀不能落到科创板（曾按 names[0] 误归 star）。"""
    assert profile_of_symbol("920001", TWO_TRACK) == "main"
    assert profile_of_symbol("899050", TWO_TRACK) == "main"
    assert profile_of_symbol("688001", TWO_TRACK) == "star"
    assert profile_of_symbol("600000", TWO_TRACK) == "main"


# ---------------------------------------------------------------- 3. 深合并
def test_profile_overrides_are_isolated():
    star = profile_cfg(TWO_TRACK, "star")
    main = profile_cfg(TWO_TRACK, "main")
    base = profile_cfg(TWO_TRACK, "star")   # 两次调用应为独立副本

    # star 覆盖生效
    assert star["signals"]["top_k_recommend"] == 4
    assert star["signals"]["max_star_frac"] == 0
    assert star["risk_rules"]["max_positions"] == 4
    assert star["risk_rules"]["stop_loss_pct"] == 0.12
    assert star["risk_rules"]["ma_stop_period"] == 10
    assert star["paper"]["initial_capital"] == 300_000.0
    assert star["_profile"] == "star" and star["_profile_label"] == "科创板"

    # main 未被 star 覆盖污染
    assert main["signals"]["top_k_recommend"] == 5
    assert main["risk_rules"]["stop_loss_pct"] == 0.08
    assert main["paper"]["initial_capital"] == 700_000.0

    # 深合并返回副本：改一个不影响另一个
    star["signals"]["top_k_recommend"] = 99
    assert base["signals"]["top_k_recommend"] == 4


def test_untouched_sections_inherit_base():
    star = profile_cfg(TWO_TRACK, "star")
    assert star["ml"]["label_h"] == 20          # 轨未覆盖 → 继承基础
    assert star["signals"]["board_pool_normalize"] is True   # 轨未覆盖该键


# ---------------------------------------------------------------- 4. 过滤
def test_filter_symbols_per_track():
    uni = ["688001", "600000", "000001", "300750", "689009"]
    assert filter_symbols(uni, TWO_TRACK, "star") == ["688001", "689009"]
    assert filter_symbols(uni, TWO_TRACK, "main") == ["600000", "000001", "300750"]


# ---------------------------------------------------------------- 5. has_column
class _FakeStore:
    def __init__(self, cols):
        self._cols = cols

    def query(self, sql, params=()):
        if "PRAGMA" in sql.upper():
            return [(i, c) for i, c in enumerate(self._cols)]
        return []


def test_has_column_detects_migration_state():
    assert has_column(_FakeStore(["symbol", "qty"]), "paper_position") is False
    assert has_column(
        _FakeStore(["symbol", "qty", "profile"]), "paper_position") is True


def test_has_column_survives_broken_store():
    class _Boom:
        def query(self, *a, **k):
            raise RuntimeError("no db")

    assert has_column(_Boom(), "anything") is False


# ---------------------------------------------------------------- 默认轨
def test_default_profiles_cover_star_and_main_without_overlap():
    star = set(DEFAULT_PROFILES["star"]["boards"])
    main = set(DEFAULT_PROFILES["main"]["boards"])
    assert star == {"688", "689"}
    assert not (star & main), "默认轨的 boards 不得重叠"
    # 主板 + 创业板都在 main 里（用户口径：科创板 vs 普通A股）
    for b in ("600", "601", "603", "605", "000", "001", "002", "003", "300", "301"):
        assert b in main, f"{b} 应属于 main 轨"
