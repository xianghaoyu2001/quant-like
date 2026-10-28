# -*- coding: utf-8 -*-
"""回测单模型模式（--only-model）回归（2026-10-28）。

背景：用户要用回测看单模型性能。旧 CLI 没有显式入口，只能靠改 status/改名/
删注册表行 —— 而回测实际用 models_timeline(include_retired=True)，status 与
名字都不影响选模型，于是出现"两次回测结果位级相同"的混乱。
本文件锁 resolve_pinned_model 的解析语义。
"""
from __future__ import annotations

import joblib
import pytest

from aiq.data.sqlite_store import SqliteStore
from aiq.pipeline.backtest import resolve_pinned_model


@pytest.fixture
def pinned_env(tmp_path):
    store = SqliteStore(tmp_path / "test.db")
    mdir = tmp_path / "models"
    mdir.mkdir()
    art = mdir / "lgb_lgb_test_v1_main.joblib"
    joblib.dump({"model": {"x": 1}, "cols": ["f_x"]}, art)
    store.register_model({
        "model_version": "lgb_test_v1_main", "kind": "lgb",
        "path": str(art), "trained_at": "2026-10-28T00:00:00",
        "params_json": "{}", "metrics_json": "{}",
        "train_end_date": "2025-11-20", "regime": None, "profile": "main",
    }, keep_active=1)
    cfg = {"paths": {"data_dir": str(tmp_path), "db_file": "test.db"}}
    return cfg, store, art


def test_resolve_pinned_model_by_version(pinned_env):
    cfg, _, art = pinned_env
    got = resolve_pinned_model(cfg, "lgb_test_v1_main")
    assert got == str(art)


def test_resolve_pinned_model_by_path(pinned_env):
    cfg, _, art = pinned_env
    assert resolve_pinned_model(cfg, str(art)) == str(art)


def test_resolve_pinned_model_unknown_version(pinned_env):
    cfg, _, _ = pinned_env
    with pytest.raises(LookupError):
        resolve_pinned_model(cfg, "lgb_does_not_exist")


def test_resolve_pinned_model_missing_file(pinned_env, tmp_path):
    cfg, _, _ = pinned_env
    with pytest.raises(FileNotFoundError):
        resolve_pinned_model(cfg, str(tmp_path / "nope.joblib"))


def test_cli_backtest_has_only_model_arg():
    """真实 CLI --help 必须列出 --only-model（防"加了参数但没接上"）。"""
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-X", "utf8", "-m", "aiq.cli",
                        "backtest", "--help"],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=120)
    out = (r.stdout or "") + (r.stderr or "")
    assert r.returncode == 0, out[-500:]
    assert "--only-model" in out


def test_cmd_backtest_only_model_path(monkeypatch):
    """回归：--only-model 分支不能因函数内局部 Path 导入而 UnboundLocalError。"""
    from types import SimpleNamespace
    import aiq.cli as cli
    import aiq.pipeline.backtest as bt

    monkeypatch.setattr(cli, "load_config", lambda: {"paths": {"data_dir": "/x"}})
    monkeypatch.setattr(bt, "resolve_pinned_model",
                        lambda cfg, v: "/tmp/lgb_lgb_test.main.joblib")

    class _R:
        metrics = {"total_return": 0.01}

    monkeypatch.setattr(bt, "run_offline_backtest",
                        lambda cfg, **kw: _R())
    args = SimpleNamespace(start="2026-01-07", end="2026-09-17", top_k=10,
                           min_score=None, allow_future_trained=True,
                           only_model="lgb_lgb_test.main", scan=False)
    rc = cli.cmd_backtest(args)
    assert rc == 0


def test_bt_boards_uses_universe_boards():
    """2026-10-28：回测必须把 universe.boards 传给 prepare_bt_data（实盘同池）。"""
    from aiq.pipeline.backtest import _bt_boards
    cfg = {"universe": {"boards": ["600", "000", "002"]}}
    assert _bt_boards(cfg) == ["600", "000", "002"]
    assert _bt_boards({}) is None
    assert _bt_boards({"universe": {"boards": []}}) is None


def test_offline_backtest_passes_boards_to_prepare():
    """源码级回归：_run_offline_backtest_impl 必须把 boards 传下去。"""
    import inspect
    import aiq.pipeline.backtest as bt
    src = inspect.getsource(bt._run_offline_backtest_impl)
    assert "boards=_bt_boards_used" in src, (
        "回测又没传 boards —— 会重新交易实盘买不了的创业板/科创板标的")

def test_cmd_backtest_skipped_string_returns_zero(monkeypatch):
    """撞锁时返回字符串（跳过）不能让 CLI 崩（2026-10-28 服务器批量 rc=1 根因）。"""
    from types import SimpleNamespace
    import aiq.cli as cli
    import aiq.pipeline.backtest as bt

    monkeypatch.setattr(cli, "load_config", lambda: {"paths": {"data_dir": "/x"}})
    monkeypatch.setattr(bt, "run_offline_backtest",
                        lambda cfg, **kw: "已有 backtest 任务在运行，跳过本次")
    args = SimpleNamespace(start="2026-01-07", end="2026-09-17", top_k=10,
                           min_score=None, allow_future_trained=True,
                           only_model=None, scan=False)
    assert cli.cmd_backtest(args) == 0


def test_apply_live_sizing_scales_exposure():
    """2026-10-28（口径缺口 ②）：apply_live_sizing 必须按 position_frac×top_k 缩放。"""
    from aiq.pipeline.backtest import _apply_live_sizing, _live_signals_cfg
    cfg = {
        "signals": {"position_frac": 0.05, "top_k_recommend": 10},
        "profiles": {"main": {"signals": {"position_frac": 0.05, "max_frac": 0.08}}},
        "backtest": {"apply_live_sizing": True},
    }
    sig = _live_signals_cfg(cfg)
    assert sig["position_frac"] == 0.05
    out = _apply_live_sizing(cfg, 10)
    assert abs(out["backtest"]["list_signal_exposure"] - 0.5) < 1e-9
    # 关闭时不改 cfg（保持历史满仓口径）
    cfg2 = {**cfg, "backtest": {"apply_live_sizing": False}}
    out2 = _apply_live_sizing(cfg2, 10)
    assert "list_signal_exposure" not in (out2.get("backtest") or {})


def test_engine_scales_target_with_exposure():
    """引擎侧：list_signal_exposure=0.5 时总买入金额约减半（权重不触发单只上限）。"""
    import pandas as pd
    from aiq.backtest.engine import run_backtest

    dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    syms = ["600519", "600000", "000001", "600036", "601398"]
    bars = {}
    for sym in syms:
        rows = []
        for i, d in enumerate(dates):
            price = 10.0 + i
            rows.append({"symbol": sym, "trade_date": d, "open": price,
                         "close": price + 0.1, "high": price + 0.2,
                         "low": price - 0.1, "limit_up": price * 1.1,
                         "limit_down": price * 0.9, "suspended": 0})
        bars[sym] = pd.DataFrame(rows)
    base = {"initial_capital": 1_000_000.0, "commission_rate": 0.0,
            "min_commission": 0.0, "stamp_tax_rate": 0.0, "transfer_fee_rate": 0.0,
            "slippage": 0.0}
    # top_k=5 → 每只权重 0.2 < 单只上限 0.3，缩放可线性体现
    signals = {"2024-01-02": [(s, 0.9 - i * 0.01) for i, s in enumerate(syms)]}
    full = run_backtest(dict(base), signals, bars, top_k=5)
    half = run_backtest({**base, "list_signal_exposure": 0.5}, signals, bars, top_k=5)

    def _bought(r):
        return sum(t["qty"] * t["price"] for t in r.trades if t["side"] == "buy")

    v_full, v_half = _bought(full), _bought(half)
    assert v_full > 0 and v_half > 0, (v_full, v_half)
    assert abs(v_half / v_full - 0.5) < 0.08, (v_half, v_full)
