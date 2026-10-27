# -*- coding: utf-8 -*-
"""task-3 审计修复的回归测试（2026-10-27）。

覆盖条目：
  C7  models_timeline 的 profile 回退 NULL（按轨回放历史无模型）
  C8  回测/回放的实盘股票池同源过滤（ST/价格/市值/无报价）
  C10 等风险仓位接线（position_risk_target 生效；默认 0 = 旧行为）
  C11 信号层死配置显式告警
  A7  回测基准走 index_guard.resolve_benchmark（撞码个股纠正）
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

from aiq.data.sqlite_store import SqliteStore


def _store(tmp_path) -> SqliteStore:
    return SqliteStore(tmp_path / "t.db")


def _insert_model(store, version: str, trained_at: str, profile):
    store.execute(
        "INSERT OR REPLACE INTO model_registry(model_version, kind, path, "
        "trained_at, params_json, metrics_json, train_end_date, regime, profile, status) "
        "VALUES(?,?,?,?,?,?,?,?,?,?)",
        (version, "lgb", f"models/{version}.joblib", trained_at, "{}", "{}",
         "2025-11-20", None, profile, "active"))


# ----------------------------------------------------------------- C7
def test_c7_models_timeline_profile_fallback(tmp_path, caplog):
    store = _store(tmp_path)
    _insert_model(store, "m_old", "2025-07-31T10:00:00", None)
    _insert_model(store, "m_mid", "2026-07-31T10:00:00", None)
    _insert_model(store, "m_main", "2026-10-23T18:00:00", "main")

    # 旧行为（默认不开启回退）：严格按 profile 过滤
    only = store.models_timeline("lgb", profile="main")
    assert [m["model_version"] for m in only] == ["m_main"]
    # 开启回退：profile 模型 + NULL 旧代取并集（trained_at 升序）
    merged = store.models_timeline("lgb", profile="main",
                                   include_null_profile_fallback=True)
    assert [m["model_version"] for m in merged] == ["m_old", "m_mid", "m_main"]
    # 该轨完全无模型 → 回退 NULL 旧代（并 WARNING，不再静默空回测）
    with caplog.at_level("WARNING", logger="aiq.data.sqlite_store"):
        star = store.models_timeline("lgb", profile="star",
                                     include_null_profile_fallback=True)
    assert [m["model_version"] for m in star] == ["m_old", "m_mid"]
    assert any("profile=star 无任何模型" in r.message for r in caplog.records)
    # 默认关闭：行为与旧实现逐字一致
    assert store.models_timeline("lgb", profile="star") == []


# ----------------------------------------------------------------- C8
def test_c8_live_universe_mask():
    from aiq.pipeline.bt_data import _live_universe_mask
    dates = ["2026-10-20"] * 4
    feats = pd.DataFrame({"symbol": ["600001", "600002", "600003", "600004"],
                          "date": dates})
    bars = {sym: pd.DataFrame({"trade_date": dates, "close": [close] * 4})
            for sym, close in (("600001", 10.0), ("600002", 10.0),
                               ("600003", 4.9), ("600004", 10.0))}
    inst = pd.DataFrame({"symbol": ["600001", "600002", "600003", "600004"],
                         "name": ["浦发银行", "ST测试", "正常", "正常"]})
    val = pd.DataFrame({"symbol": ["600001", "600002", "600003", "600004"],
                        "trade_date": dates,
                        "market_cap": [5e9, 5e9, 5e9, 1e9]})
    mask = _live_universe_mask(feats, bars, inst, val)
    assert mask.tolist() == [True, False, False, False]
    # 市值为空 → 视为通过（与实盘快照缺市值列时跳过该过滤一致）
    val2 = val.copy()
    val2["market_cap"] = np.nan
    assert _live_universe_mask(feats, bars, inst, val2).tolist() == \
        [True, False, False, True]


# ----------------------------------------------------------------- C10
def test_c10_sigma_sizing_fracs():
    from aiq.signals.risk_rules import sigma_sizing_fracs
    dates = pd.bdate_range("2026-01-05", periods=80).strftime("%Y-%m-%d")

    def _bars(vol: float) -> pd.DataFrame:
        rng = np.random.default_rng(0)
        px = 10.0 * np.cumprod(1.0 + rng.normal(0.0, vol, len(dates)))
        return pd.DataFrame({"trade_date": dates, "close": px})

    bars_map = {"600001": _bars(0.01), "600002": _bars(0.04)}
    rules = {"position_risk_target": 0.015, "sigma_window_days": 60,
             "position_sigma_floor_mult": 0.5, "position_sigma_cap_mult": 2.0}
    fracs = sigma_sizing_fracs(bars_map, ["600001", "600002"], 0.12, rules)
    assert set(fracs) == {"600001", "600002"}
    assert fracs["600001"] > fracs["600002"]              # 低波动 → 高仓位
    assert all(0.06 <= v <= 0.24 for v in fracs.values())  # 0.5~2.0 × base
    # 默认 0 → 与旧行为逐字一致（全 base_frac）
    off = sigma_sizing_fracs(bars_map, ["600001", "600002"], 0.12,
                             {"position_risk_target": 0.0})
    assert off == {"600001": 0.12, "600002": 0.12}


def test_c10_aggregate_stage_consumes_sigma():
    """静态回归锁：AggregateStage 必须在 target_qty 处消费等风险仓位。"""
    import inspect

    from aiq.pipeline.stages import aggregate
    src = inspect.getsource(aggregate.AggregateStage.run)
    assert "sigma_sizing_fracs" in src
    assert "position_risk_target" in src


# ----------------------------------------------------------------- C11
def test_c11_deprecated_signal_keys(tmp_path):
    from aiq.signals import decision
    yml = tmp_path / "c.yaml"
    yml.write_text(
        "signals:\n  buy_threshold: 0.6\n  top_k_recommend: 5\n"
        "profiles:\n  main:\n    signals:\n      sell_threshold: 0.3\n",
        encoding="utf-8")
    hits = decision.warn_deprecated_signal_keys(config_path=str(yml))
    assert "signals.buy_threshold" in hits
    assert "profiles.main.signals.sell_threshold" in hits
    clean = tmp_path / "clean.yaml"
    clean.write_text("signals:\n  top_k_recommend: 5\n", encoding="utf-8")
    assert decision.warn_deprecated_signal_keys(config_path=str(clean)) == []


def test_c11_production_config_has_no_live_dead_keys():
    """生产配置若显式写了死键应被检出（当前 repo 配置里没有；仅回归锁）。"""
    from aiq.signals.decision import _DEPRECATED_SIGNAL_KEYS
    assert "buy_threshold" in _DEPRECATED_SIGNAL_KEYS
    assert "rl_mode" in _DEPRECATED_SIGNAL_KEYS


# ----------------------------------------------------------------- A7
def test_a7_benchmark_resolution(monkeypatch):
    from aiq.pipeline import bt_data
    mod = types.ModuleType("aiq.data.index_guard")

    def resolve_benchmark(store, wanted, fallback="000300"):
        if str(wanted) == "000688":
            return fallback, "000688 是国城矿业个股（撞码）"
        return str(wanted), "index ok"

    mod.resolve_benchmark = resolve_benchmark
    mod.is_index_symbol = lambda store, sym: str(sym) == "000300"
    monkeypatch.setitem(sys.modules, "aiq.data.index_guard", mod)

    cfg = {"backtest": {"benchmark": "000688"}}
    assert bt_data._resolve_benchmark(cfg, store=None) == "000300"
    assert cfg["backtest"]["benchmark"] == "000300"   # 写回供调用方取基准曲线
    cfg2 = {"backtest": {"benchmark": "000300"}}
    assert bt_data._resolve_benchmark(cfg2, store=None) == "000300"
    assert cfg2["backtest"]["benchmark"] == "000300"
