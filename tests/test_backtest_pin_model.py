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
