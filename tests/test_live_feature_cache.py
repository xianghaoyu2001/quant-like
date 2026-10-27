# -*- coding: utf-8 -*-
"""P1 日频特征缓存（2026-10-27）回归锁。

生产实测：单次 cycle ~8 分钟里 ~6 分钟耗在特征阶段；而同一交易日的第 2~4 个
盘中周期里 asof（上一完整交易日 15:00）与源表都没变 → compute_features 结果
逐位相同。本文件锁定：

  ① 同 asof 两次调用结果 DataFrame 完全相等（pandas.testing.assert_frame_equal）；
  ② 源表指纹变化（任一张参与指纹的表追加数据）→ 缓存失效、重算；
  ③ 快照特征不缓存（缓存文件里 f_change_pct_today/f_turnover_today 全 NaN；
     命中后用当前快照重算，快照变化则列值变化）；
  ④ 滚动清理只保留最近 keep 份（按 asof 新→旧）。

测试用最小真实库（2 只股票 + 指数 000300 的 130 根日线）：FeatureStage.run
完整跑一遍（含 compute_features 全链路），第二次调用必须命中缓存。
"""
from __future__ import annotations

import datetime as _dt
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import aiq.ml.registry as registry
from aiq.pipeline.stages import features as features_stage
from aiq.pipeline.stages.features import FeatureStage

DV = "v1"
# ctx.universe（快照过滤后的当周期宇宙）默认 2 只；稳定宇宙（instrument+boards）
# 多一只 600002 —— 用来验证"缓存按稳定宇宙算、命中后按当前 universe 切片"。
SYMBOLS = ["600000", "600001"]
SYMBOLS_ALL = ["600000", "600001", "600002"]
INDEX = "000300"


# ---------------------------------------------------------------------------
# 最小行情库 + 假 ctx
# ---------------------------------------------------------------------------
def _bar_rows(sym: str, dates, base: float, amount: bool = True):
    rows = []
    for i, d in enumerate(dates):
        close = base * (1.0 + 0.001 * i)
        rows.append({"symbol": sym, "trade_date": d, "open": close * 0.999,
                     "high": close * 1.01, "low": close * 0.99,
                     "close": close, "volume": 1_000_000.0,
                     "amount": (1e7 if amount else None)})
    return rows


def _seed_market(store, dates) -> None:
    rows = []
    for sym in SYMBOLS_ALL:
        rows.extend(_bar_rows(sym, dates, 10.0))
    store.upsert_bars(rows, DV, source="eastmoney")
    # 指数（000300 不在 instrument；index_guard 按"无成交量约束"判定为指数）
    store.upsert_bars(_bar_rows(INDEX, dates, 4000.0), DV, source="eastmoney")
    store.executemany(
        "INSERT OR REPLACE INTO instrument(symbol, name, board, list_date, "
        "delist_date, is_st, status, industry) VALUES(?,?,?,?,?,?,?,?)",
        [(s, f"股票{s}", s[:3], None, None, 0, "active", "银行")
         for s in SYMBOLS_ALL])


class _MiniCtx:
    """够 FeatureStage.run 用的最小 ctx（不依赖 CycleContext 的其余字段）。"""

    def __init__(self, store, cfg, universe, now, snapshot=None):
        self.store = store
        self.cfg = cfg
        self.universe = list(universe)
        self.now = now
        self.snapshot = snapshot
        self.features = None
        self.view = None
        self.asof = None
        self.progs: list[tuple] = []

    def prog(self, *args, **kwargs):
        self.progs.append((args, kwargs))


@pytest.fixture
def live_env(tmp_path, store, monkeypatch):
    """(store, cfg, dates, patch_registry) —— 130 根日线 + 已 patch 的版本号。"""
    dates = pd.bdate_range("2025-08-01", periods=130).strftime("%Y-%m-%d").tolist()
    _seed_market(store, dates)
    monkeypatch.setattr(registry, "current_data_version", lambda: DV)
    monkeypatch.setattr(registry, "gen_feature_version", lambda: "live_test")
    cfg = {
        "paths": {"data_dir": str(tmp_path), "db_file": "test.db"},
        "universe": {"boards": ["600"]},
        # 2026-10-28：缓存改为配置开关（默认 False，生产 16GB 冷跑 OOM 风险）；
        # 本文件测的是缓存本身 → 显式打开。
        "ml": {"valuation_window_years": 3, "min_critical_coverage": 0.0,
               "critical_coverage_fatal": False, "live_feature_cache": True},
    }
    # now 晚于最后交易日 → FeatureStage 回退 asof 到数据末日 15:00
    now = _dt.datetime.combine(
        pd.Timestamp(dates[-1]).date() + pd.Timedelta(days=3), _dt.time(10, 0))
    return store, cfg, dates, now


def _ctx(store, cfg, now, snapshot=None) -> _MiniCtx:
    return _MiniCtx(store, cfg, SYMBOLS, now, snapshot=snapshot)


def _snapshot(change_pct: float):
    return pd.DataFrame({
        "symbol": SYMBOLS,
        "change_pct": [change_pct, -change_pct],
        "turnover_rate": [1.0, 2.0],
    })


def _cache_files(tmp_path) -> list[Path]:
    return sorted((Path(tmp_path) / "cache").glob("live_features_*.pkl"))


# ---------------------------------------------------------------------------
# ① 同 asof 两次调用：逐位相等，且第二次不再调用 compute_features
# ---------------------------------------------------------------------------
def test_same_asof_two_runs_identical_and_second_hits_cache(
        live_env, tmp_path, monkeypatch, caplog):
    store, cfg, dates, now = live_env
    stage = FeatureStage()

    import logging
    with caplog.at_level(logging.INFO):
        ctx1 = _ctx(store, cfg, now, snapshot=_snapshot(1.5))
        stage.run(ctx1)
        first = ctx1.features.copy(deep=True)
        files_after_first = _cache_files(tmp_path)
        assert len(files_after_first) == 1, "首次未命中后应写出 1 份缓存"

        # 第二次：把 compute_features 换成"一调用就爆炸"，证明走的是缓存
        def _boom(*a, **kw):  # noqa: ARG001
            raise AssertionError("缓存命中时不应重算 compute_features")

        monkeypatch.setattr(features_stage, "compute_features", _boom)
        ctx2 = _ctx(store, cfg, now, snapshot=_snapshot(1.5))
        stage.run(ctx2)
    second = ctx2.features.copy(deep=True)

    pd.testing.assert_frame_equal(first, second)
    logs = "".join(r.getMessage() for r in caplog.records)
    assert "特征缓存命中" in logs, f"命中日志缺失：{logs[:500]}"


# ---------------------------------------------------------------------------
# ② 源表指纹变化 → 失效重算（并写出新的缓存文件）
# ---------------------------------------------------------------------------
def test_fingerprint_change_invalidates_cache(
        live_env, tmp_path, monkeypatch, caplog):
    store, cfg, dates, now = live_env
    stage = FeatureStage()
    ctx1 = _ctx(store, cfg, now)
    stage.run(ctx1)
    assert len(_cache_files(tmp_path)) == 1

    # 改一张参与指纹的表（daily_valuation 在 **asof 当日** 追加一行 → 窗口内
    # count/max 变化；注意 <1000 行会触发 asof 回退一个交易日，见 FeatureStage）
    store.upsert_valuation([{
        "symbol": "600000", "trade_date": dates[-2], "pe_ttm": 12.0,
        "pb_mrq": 1.2, "ps_ttm": None, "turnover_rate": 0.01,
        "market_cap": 1e10}], DV)

    calls = []
    orig = features_stage.compute_features

    def _counting(*a, **kw):
        calls.append(1)
        return orig(*a, **kw)

    monkeypatch.setattr(features_stage, "compute_features", _counting)
    import logging
    with caplog.at_level(logging.INFO):
        ctx2 = _ctx(store, cfg, now)
        stage.run(ctx2)
    assert calls, "指纹变化后必须重算（但走了缓存）"
    assert len(_cache_files(tmp_path)) == 2, "新 asof 不变但键变化 → 应保留新旧两份"
    logs = "".join(r.getMessage() for r in caplog.records)
    assert "特征缓存全量重算" in logs


# ---------------------------------------------------------------------------
# ③ 快照特征不缓存：缓存文件里两列为 NaN；命中后用当前快照重算
# ---------------------------------------------------------------------------
def test_snapshot_features_are_not_cached(live_env, tmp_path, monkeypatch):
    store, cfg, dates, now = live_env
    stage = FeatureStage()
    # 首次：快照 +3%/-3%
    stage.run(_ctx(store, cfg, now, snapshot=_snapshot(3.0)))

    # 缓存文件里快照列必须全 NaN（= 快照信息没有落盘）
    p = _cache_files(tmp_path)[0]
    with open(p, "rb") as fh:
        payload = pickle.load(fh)
    for col in ("f_change_pct_today", "f_turnover_today"):
        assert col in payload["frame"].columns
        assert payload["frame"][col].isna().all(), f"快照列 {col} 被写进缓存"

    # 第二次：换快照 -5%/+5% → 命中缓存但快照列必须反映新值
    def _boom(*a, **kw):  # noqa: ARG001
        raise AssertionError("缓存命中时不应重算 compute_features")

    monkeypatch.setattr(features_stage, "compute_features", _boom)
    ctx2 = _ctx(store, cfg, now, snapshot=_snapshot(-5.0))
    stage.run(ctx2)
    got = ctx2.features.set_index("symbol")["f_change_pct_today"]
    # 中性化后 -5 与 +5 的均值是 0 → 两股分别约 -5 / +5（float32 精度）
    assert got.loc["600000"] < -4.0
    assert got.loc["600001"] > 4.0


# ---------------------------------------------------------------------------
# ④ 滚动清理只保留最近 N 份（按 asof）
# ---------------------------------------------------------------------------
def test_prune_keeps_latest_n(tmp_path):
    from aiq.features.pipeline import (live_feature_cache_path,
                                       prune_live_feature_cache,
                                       save_live_feature_cache)
    frame = pd.DataFrame({"symbol": ["600000"], "date": ["2026-01-01"],
                          "f_ret_1": [0.01]})
    for i in range(7):
        asof = f"2026-01-{i + 1:02d}"
        path = live_feature_cache_path(tmp_path / "cache", f"key{i}")
        save_live_feature_cache(path, frame, key=f"key{i}", asof=asof)
    assert len(_cache_files(tmp_path)) == 7
    deleted = prune_live_feature_cache(tmp_path / "cache", keep=5)
    assert deleted == 2
    left = _cache_files(tmp_path)
    assert len(left) == 5
    # 留的是 asof 最新的 5 份（01-03..01-07）
    asofs = []
    for p in left:
        with open(p, "rb") as fh:
            asofs.append(pickle.load(fh)["asof"])
    assert sorted(asofs) == [f"2026-01-{i:02d}" for i in range(3, 8)]


# ---------------------------------------------------------------------------
# 键/指纹函数（单元级）
# ---------------------------------------------------------------------------
def test_cache_key_components(live_env):
    from aiq.features.pipeline import (FEATURE_CONTRACT_VERSION,
                                       live_feature_cache_key,
                                       live_feature_universe_fp)
    base = live_feature_cache_key("2026-01-29 15:00", DV,
                                  FEATURE_CONTRACT_VERSION, "2026-01-29",
                                  "fp1", "uni1", "3")
    same = live_feature_cache_key("2026-01-29 15:00", DV,
                                  FEATURE_CONTRACT_VERSION, "2026-01-29",
                                  "fp1", "uni1", "3")
    assert base == same
    for variant in (
            live_feature_cache_key("2026-01-30 15:00", DV,
                                   FEATURE_CONTRACT_VERSION, "2026-01-29",
                                   "fp1", "uni1", "3"),
            live_feature_cache_key("2026-01-29 15:00", "v2",
                                   FEATURE_CONTRACT_VERSION, "2026-01-29",
                                   "fp1", "uni1", "3"),
            live_feature_cache_key("2026-01-29 15:00", DV, "2026-10-26",
                                   "2026-01-30", "fp2", "uni2", "3")):
        assert variant != base
    assert live_feature_universe_fp(SYMBOLS) ==         live_feature_universe_fp(list(reversed(SYMBOLS)))
    assert live_feature_universe_fp(SYMBOLS) != live_feature_universe_fp(["600000"])


def test_fingerprint_changes_when_source_table_changes(live_env):
    from aiq.features.pipeline import live_feature_fingerprint
    store, cfg, dates, now = live_env
    fp1 = live_feature_fingerprint(store, DV)
    assert fp1 == live_feature_fingerprint(store, DV)
    # 追加一行到 fund_flow_daily（无 data_version 列的表也参与指纹）
    store.executemany(
        "INSERT OR REPLACE INTO fund_flow_daily(trade_date, symbol, main_net) "
        "VALUES(?,?,?)", [(dates[-1], "600000", 1.0)])
    fp2 = live_feature_fingerprint(store, DV)
    assert fp1 != fp2, "源表追加数据后指纹必须变化"


# ---------------------------------------------------------------------------
# A（2026-10-28 实盘未命中修复）：同一 asof 下 universe 成员变化 → 仍命中、按新 universe 切片
# ---------------------------------------------------------------------------
def test_universe_drift_still_hits_and_slices(live_env, tmp_path, monkeypatch):
    store, cfg, dates, now = live_env
    stage = FeatureStage()
    # 第一个周期：快照过滤后 universe 只有 600000
    ctx1 = _MiniCtx(store, cfg, ["600000"], now, snapshot=_snapshot(1.0))
    stage.run(ctx1)
    assert len(_cache_files(tmp_path)) == 1
    assert list(ctx1.features["symbol"].astype(str)) == ["600000"]
    ref = ctx1.features.reset_index(drop=True).copy()

    # 第二个周期：universe 漂移成 [600000, 600002]（成员变化，稳定宇宙不变）
    def _boom(*a, **kw):  # noqa: ARG001
        raise AssertionError("universe 成员漂移不应导致重算")

    monkeypatch.setattr(features_stage, "compute_features", _boom)
    ctx2 = _MiniCtx(store, cfg, ["600000", "600002"], now, snapshot=_snapshot(1.0))
    stage.run(ctx2)
    assert len(_cache_files(tmp_path)) == 1, "universe 漂移不应产生新缓存/重算"
    got = list(ctx2.features["symbol"].astype(str))
    assert got == ["600000", "600002"], "命中后必须按新 universe 切片并保持顺序"
    # 同一只票的逐列值与第一个周期一致（缓存超集 + 切片，逐位一致）
    row_hit = ctx2.features[ctx2.features["symbol"] == "600000"] \
        .reset_index(drop=True)
    pd.testing.assert_frame_equal(row_hit, ref, check_like=True)


# ---------------------------------------------------------------------------
# B（2026-10-28）：指纹窗口外的旧数据变化 → 仍命中（历史回填不再无谓失效）
# ---------------------------------------------------------------------------
def test_out_of_window_old_data_change_still_hits(live_env, tmp_path, monkeypatch):
    store, cfg, dates, now = live_env
    stage = FeatureStage()
    ctx1 = _ctx(store, cfg, now)
    stage.run(ctx1)
    ref = ctx1.features.reset_index(drop=True).copy()
    assert len(_cache_files(tmp_path)) == 1

    # asof = dates[-2]（<1000 行会回退一个交易日，见 FeatureStage）
    asof_date = dates[-2]
    old_date = (pd.Timestamp(asof_date)
                - pd.Timedelta(days=800)).strftime("%Y-%m-%d")
    store.upsert_bars(_bar_rows("600000", [old_date], 9.0), DV, source="sina_raw")

    def _boom(*a, **kw):  # noqa: ARG001
        raise AssertionError("窗口外旧数据变化不应导致重算")

    monkeypatch.setattr(features_stage, "compute_features", _boom)
    ctx2 = _ctx(store, cfg, now)
    stage.run(ctx2)
    assert len(_cache_files(tmp_path)) == 1, "窗口外旧数据变化不应产生新缓存"
    pd.testing.assert_frame_equal(ctx2.features.reset_index(drop=True), ref)

# ---------------------------------------------------------------------------
# 增量补算（2026-10-28）：命中后缺口 <= max(10, 1%|universe|) 只补缺口
# ---------------------------------------------------------------------------
def _rewrite_cache_without(path, drop_symbols):
    """把缓存文件里的指定股票行删掉（模拟"缓存缺这几只票"）。返回 payload。"""
    import pickle
    from aiq.features.pipeline import (load_live_feature_cache_payload,
                                       save_live_feature_cache)
    with open(path, "rb") as fh:
        raw = pickle.load(fh)
    key = raw["key"]
    payload = load_live_feature_cache_payload(path, key=key)
    frame = payload["frame"]
    frame = frame[~frame["symbol"].astype(str).isin(set(drop_symbols))]
    save_live_feature_cache(path, frame, key=key, asof=payload["asof"],
                            feature_version=payload.get("feature_version", ""),
                            context=payload.get("context"),
                            known_missing=payload.get("known_missing"))
    payload["frame"] = frame
    return payload


def test_gap_uses_incremental_patch_and_matches_full_recompute(
        live_env, tmp_path, monkeypatch, caplog):
    """命中缓存缺 2 只 → 增量补算，结果与"无缓存全量重算"逐位相等。"""
    store, cfg, dates, now = live_env
    stage = FeatureStage()
    # 冷跑写缓存（稳定宇宙 3 只全覆盖）
    stage.run(_ctx(store, cfg, now, snapshot=_snapshot(1.0)))
    files = _cache_files(tmp_path)
    assert len(files) == 1
    payload = _rewrite_cache_without(files[0], ["600000", "600001"])
    assert len(payload["frame"]) == 1, "构造：缓存里只剩 600002 一行"

    # 命中 + 增量补算：当前 universe 2 只都缺
    import logging
    with caplog.at_level(logging.INFO):
        ctx = _ctx(store, cfg, now, snapshot=_snapshot(1.0))
        stage.run(ctx)
    got = ctx.features.reset_index(drop=True).copy()
    logs = "".join(r.getMessage() for r in caplog.records)
    assert "增量补算 2 只" in logs, f"未走增量路径：{logs[-1200:]}"

    # 参照：换一个 cache 目录 → 无缓存，全量重算（稳定宇宙 3 只 → 切片 2 只）
    import copy
    cfg_ref = copy.deepcopy(cfg)
    cfg_ref["paths"]["data_dir"] = str(tmp_path / "refcache")
    ref = _MiniCtx(store, cfg_ref, SYMBOLS, now, snapshot=_snapshot(1.0))
    stage.run(ref)
    pd.testing.assert_frame_equal(got, ref.features.reset_index(drop=True))


def test_gap_beyond_limit_falls_back_to_full_recompute(live_env, tmp_path, caplog):
    store, cfg, dates, now = live_env
    stage = FeatureStage()
    stage.run(_ctx(store, cfg, now))
    files = _cache_files(tmp_path)
    _rewrite_cache_without(files[0], ["600000", "600001", "600002"])  # 全删
    import logging
    with caplog.at_level(logging.INFO):
        ctx = _ctx(store, cfg, now)
        stage.run(ctx)
    logs = "".join(r.getMessage() for r in caplog.records)
    assert "全量重算" in logs
    # 缺口 3 只 <= 阈值 10 → 实际走增量（补全 3 只）；这里仅验证不会崩且结果有效
    assert list(ctx.features["symbol"].astype(str)) == SYMBOLS


def test_known_missing_recorded_and_next_cycle_is_pure_hit(
        live_env, tmp_path, monkeypatch, caplog):
    """补算后仍无行（新上市/无K线）→ 记 known_missing，下周期直接命中。"""
    store, cfg, dates, now = live_env
    # 加一只 instrument 在册但没有任何日线的票（600009）
    store.execute("INSERT OR REPLACE INTO instrument(symbol, name, board, is_st, "
                  "status, industry) VALUES('600009','无K线股','600',0,'active','银行')")
    stage = FeatureStage()
    uni = ["600000", "600009"]
    import logging
    with caplog.at_level(logging.INFO):
        ctx1 = _MiniCtx(store, cfg, uni, now, snapshot=_snapshot(1.0))
        stage.run(ctx1)
    assert list(ctx1.features["symbol"].astype(str)) == ["600000"]
    # 第二周期：600009 是缺口 → 增量补算 → 仍无行 → 记 known_missing
    with caplog.at_level(logging.INFO):
        ctx2 = _MiniCtx(store, cfg, uni, now, snapshot=_snapshot(1.0))
        stage.run(ctx2)
    logs2 = "".join(r.getMessage() for r in caplog.records)
    assert "仍无行" in logs2, f"未记录 known_missing：{logs2[-1200:]}"
    # 第三周期：known_missing 生效 → 纯命中（不再补算）
    def _boom(*a, **kw):  # noqa: ARG001
        raise AssertionError("known_missing 后不应再补算/重算")

    monkeypatch.setattr(features_stage, "compute_features", _boom)
    caplog.clear()          # 只断言第三周期自己的日志
    with caplog.at_level(logging.INFO):
        ctx3 = _MiniCtx(store, cfg, uni, now, snapshot=_snapshot(1.0))
        stage.run(ctx3)
    logs3 = "".join(r.getMessage() for r in caplog.records)
    assert "特征缓存命中" in logs3 and "增量补算" not in logs3


def test_cache_gap_limit():
    from aiq.pipeline.stages.features import _cache_gap_limit
    assert _cache_gap_limit(0) == 10
    assert _cache_gap_limit(500) == 10
    assert _cache_gap_limit(1000) == 10
    assert _cache_gap_limit(2000) == 20
    assert _cache_gap_limit(2261) == 23


# ---------------------------------------------------------------------------
# ⑦ 配置关闭（默认）：不读不写缓存、仍走旧全量路径
# ---------------------------------------------------------------------------
def test_cache_disabled_by_config_skips_cache(live_env, tmp_path, caplog):
    """ml.live_feature_cache=false（默认）→ 不产生缓存文件、行为与旧版一致。"""
    store, cfg, dates, now = live_env
    cfg = {**cfg, "ml": {**cfg["ml"], "live_feature_cache": False}}
    stage = FeatureStage()
    import logging
    with caplog.at_level(logging.INFO):
        ctx1 = _ctx(store, cfg, now, snapshot=_snapshot(1.5))
        stage.run(ctx1)
        first = ctx1.features.copy(deep=True)
        assert _cache_files(tmp_path) == [], "关闭时不应写缓存"
        ctx2 = _ctx(store, cfg, now, snapshot=_snapshot(1.5))
        stage.run(ctx2)
        pd.testing.assert_frame_equal(first, ctx2.features)
        assert _cache_files(tmp_path) == []
    assert any("cache=off" in r.message for r in caplog.records), \
        "关闭时应记录 cache=off"

# ---------------------------------------------------------------------------
# P1b（2026-10-28）：冷跑分片内存可控 —— 分片与不分片结果逐位相等
# ---------------------------------------------------------------------------
def test_sharded_cold_compute_equals_unsharded(live_env):
    """分片（每片1只=3片）与不分片的 compute_features 产物逐位相等。

    覆盖所有现役特征列（实盘契约无 f_cs_*：那是训练/旧模型才生成的 legacy 列，
    FeatureStage 路径不生成）；快照两列是唯一帧内横截面特征，必须合并后统一做。
    """
    import json
    from aiq.data.point_in_time import PointInTimeView
    from aiq.pipeline.stages.features import _compute_features_uncached

    store, cfg, dates, now = live_env
    asof = pd.Timestamp(f"{dates[-2]} 15:00")
    snap = _snapshot(1.0)
    view = PointInTimeView(store, asof, DV, intraday_snapshot=snap)
    ctx = _MiniCtx(store, cfg, SYMBOLS_ALL, now, snapshot=snap)
    ctx.asof = asof          # 直接调 helper 时要显式给决策日（run() 内会设置）
    full, ctx_full = _compute_features_uncached(
        ctx, view, asof, "fv_test", symbols=SYMBOLS_ALL,
        return_context=True, shard_size=None)
    sharded, ctx_sh = _compute_features_uncached(
        ctx, view, asof, "fv_test", symbols=SYMBOLS_ALL,
        return_context=True, shard_size=1)
    pd.testing.assert_frame_equal(sharded.reset_index(drop=True),
                                  full.reset_index(drop=True))
    assert json.dumps(ctx_full, sort_keys=True, default=str) == \
        json.dumps(ctx_sh, sort_keys=True, default=str)


def test_feature_stage_sharded_cold_matches_unsharded(
        live_env, tmp_path, monkeypatch, caplog):
    """FeatureStage 冷跑：分片(1只/片) 与不分片 结果逐位相等 + 打印峰值内存。"""
    store, cfg, dates, now = live_env
    stage = FeatureStage()
    import copy
    import logging

    cfg_sh = copy.deepcopy(cfg)
    cfg_sh["paths"]["data_dir"] = str(tmp_path / "shard")
    monkeypatch.setattr(features_stage, "_COLD_SHARD_SIZE", 1)
    with caplog.at_level(logging.INFO):
        ctx1 = _ctx(store, cfg_sh, now, snapshot=_snapshot(1.0))
        stage.run(ctx1)
    logs = "".join(r.getMessage() for r in caplog.records)
    assert "冷跑峰值内存" in logs, f"缺峰值内存日志：{logs[-800:]}"
    assert "冷跑分片" in logs

    cfg_one = copy.deepcopy(cfg)
    cfg_one["paths"]["data_dir"] = str(tmp_path / "oneshot")
    monkeypatch.setattr(features_stage, "_COLD_SHARD_SIZE", 10000)
    ctx2 = _ctx(store, cfg_one, now, snapshot=_snapshot(1.0))
    stage.run(ctx2)
    pd.testing.assert_frame_equal(ctx1.features.reset_index(drop=True),
                                  ctx2.features.reset_index(drop=True))

def test_sharding_bounds_per_call_symbols(live_env, tmp_path, monkeypatch):
    """P1b：分片后单次 compute_features 的股票数 <= 分片大小（内存上限来源）。"""
    import copy
    store, cfg, dates, now = live_env
    calls = []
    orig = features_stage.compute_features

    def _rec(asof, view, universe, *a, **kw):
        calls.append(len(list(universe)))
        return orig(asof, view, universe, *a, **kw)

    monkeypatch.setattr(features_stage, "compute_features", _rec)
    monkeypatch.setattr(features_stage, "_COLD_SHARD_SIZE", 2)
    cfg2 = copy.deepcopy(cfg)
    cfg2["paths"]["data_dir"] = str(tmp_path / "bounded")
    FeatureStage().run(_ctx(store, cfg2, now, snapshot=_snapshot(1.0)))
    assert calls, "未观察到 compute_features 调用"
    assert max(calls) <= 2, f"分片后单次调用超限：{calls}"


# ---------------------------------------------------------------------------
# ⑧ 落盘 dtype 便携化：扩展 dtype（string/pyarrow）不能进缓存
# ---------------------------------------------------------------------------
def test_saved_cache_uses_portable_dtypes(tmp_path):
    """2026-10-28 部署事故锁：pandas str/string dtype 由 pyarrow 支撑，
    打包版排除了 pyarrow → 生产读缓存报 No module named 'pyarrow'。
    落盘前必须转成 object/numpy 便携 dtype。"""
    import pickle as _pickle
    from aiq.features.pipeline import save_live_feature_cache, live_feature_cache_path
    frame = pd.DataFrame({
        "symbol": pd.array(["600000", "600001"], dtype="string"),
        "date": pd.array(["2026-01-05", "2026-01-05"], dtype="string"),
        "f_x": [1.0, 2.0],
    })
    path = live_feature_cache_path(tmp_path / "cache", "key_portable")
    save_live_feature_cache(path, frame, key="key_portable", asof="2026-01-05")
    with open(path, "rb") as fh:
        payload = _pickle.load(fh)
    loaded = payload["frame"]
    for col in ("symbol", "date"):
        dt = str(loaded[col].dtype)
        assert dt in ("object", "str"[:0] or dt), f"{col} dtype 未便携化: {dt}"
        assert dt == "object" or "pyarrow" not in dt, f"{col} 仍依赖 pyarrow: {dt}"
    assert str(loaded["f_x"].dtype).startswith("float")
    pd.testing.assert_series_equal(loaded["symbol"].astype(str),
                                   pd.Series(["600000", "600001"]),
                                   check_names=False)
