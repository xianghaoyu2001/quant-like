"""P0-2 回归锁：特征缓存必须感知"日线前复权轮转原地改写"。

轮转在同一 data_version 下原地改写最近 N 天 close，而缓存只按 symbol 最大日期
增量 → 被改写日期的缓存特征永久停在旧价；训练（读缓存）与实盘（全量重算）对
同一 (symbol,date) 给出不同特征值，且污染恰是时间衰减权重最高的最近行。
"""

from __future__ import annotations

import time
from pathlib import Path

from aiq.data.sqlite_store import SqliteStore
from aiq.features.pipeline import _rotation_cutoff_after


def _mk(tmp_path, rotate_at: str | None, win_start: str | None = None):
    cache = tmp_path / "feat_cache.pkl"
    cache.write_bytes(b"stub")
    store = SqliteStore(Path(tmp_path) / "t.db")
    if rotate_at:
        store.execute("INSERT OR REPLACE INTO app_state(k, v) "
                      "VALUES('bars_rotate_at', ?)", (rotate_at,))
    if win_start:
        store.execute("INSERT OR REPLACE INTO app_state(k, v) "
                      "VALUES('bars_rotate_window_start', ?)", (win_start,))
    return cache


def _patch_cfg(monkeypatch, tmp_path):
    import aiq.config as cfgmod
    monkeypatch.setattr(cfgmod, "load_config", lambda *a, **k: {
        "paths": {"data_dir": str(tmp_path), "db_file": "t.db"}})


def test_rotation_after_cache_forces_recompute(tmp_path, monkeypatch):
    """轮转晚于缓存写盘 → 返回窗口起点（触发回算）。"""
    cache = _mk(tmp_path, "2026-10-25T15:30:00+08:00", "2026-10-13")
    _patch_cfg(monkeypatch, tmp_path)
    time.sleep(0.01)
    import os
    os.utime(cache, (time.time() - 3600, time.time() - 3600))  # 缓存写于 1 小时前
    assert _rotation_cutoff_after(cache) == "2026-10-13"


def test_rotation_before_cache_no_recompute(tmp_path, monkeypatch):
    """轮转早于缓存写盘 → 缓存已是新价，不回算。"""
    cache = _mk(tmp_path, "2026-10-20T15:30:00+08:00", "2026-10-08")
    _patch_cfg(monkeypatch, tmp_path)
    assert _rotation_cutoff_after(cache) is None


def test_missing_rotation_state_no_recompute(tmp_path, monkeypatch):
    cache = _mk(tmp_path, None)
    _patch_cfg(monkeypatch, tmp_path)
    assert _rotation_cutoff_after(cache) is None


def test_missing_cache_file_no_recompute(tmp_path, monkeypatch):
    _patch_cfg(monkeypatch, tmp_path)
    assert _rotation_cutoff_after(tmp_path / "nope.pkl") is None
