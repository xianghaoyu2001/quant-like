"""P0-2 回归锁：特征缓存必须感知"日线前复权轮转原地改写"。

轮转在同一 data_version 下原地改写最近 N 天 close，而缓存只按 symbol 最大日期
增量 → 被改写日期的缓存特征永久停在旧价；训练（读缓存）与实盘（全量重算）对
同一 (symbol,date) 给出不同特征值，且污染恰是时间衰减权重最高的最近行。

## 2026-10-26 修复：原测试是"定时炸弹"

原实现把 `bars_rotate_at` 硬编码成 `2026-10-25T15:30:00+08:00`，而把缓存 mtime
设为 `time.time() - 3600`（相对当前时间）。这两个时间的关系**只在该日上午成立**：
过了那个时点，"轮转晚于缓存"的前提不再成立，测试必然失败（实测 2026-10-26 02:25
全量套件里就红了，与任何代码改动无关）。现全部改为**相对当前时间**构造。
"""

from __future__ import annotations

import os
import time
from datetime import timedelta
from pathlib import Path

from aiq.data.sqlite_store import SqliteStore
from aiq.features.pipeline import _rotation_cutoff_after


def _mk(tmp_path, rotate_delta_hours: float | None,
        win_start: str | None = None, cache_age_hours: float = 0.0):
    """建缓存 + 临时库。

    rotate_delta_hours: 轮转时刻 = 现在 + 该小时数（负数=过去）。None=不写。
    cache_age_hours:    缓存 mtime = 现在 − 该小时数（正数=更旧）。
    """
    cache = tmp_path / "feat_cache.pkl"
    cache.write_bytes(b"stub")
    if cache_age_hours:
        old = time.time() - cache_age_hours * 3600
        os.utime(cache, (old, old))
    store = SqliteStore(Path(tmp_path) / "t.db")
    if rotate_delta_hours is not None:
        from aiq.common.timezone import now as _tz_now
        at = (_tz_now() + timedelta(hours=rotate_delta_hours)).isoformat()
        store.execute("INSERT OR REPLACE INTO app_state(k, v) "
                      "VALUES('bars_rotate_at', ?)", (at,))
    if win_start:
        store.execute("INSERT OR REPLACE INTO app_state(k, v) "
                      "VALUES('bars_rotate_window_start', ?)", (win_start,))
    return cache


def _patch_cfg(monkeypatch, tmp_path):
    import aiq.config as cfgmod
    monkeypatch.setattr(cfgmod, "load_config", lambda *a, **k: {
        "paths": {"data_dir": str(tmp_path), "db_file": "t.db"}})


def test_rotation_after_cache_forces_recompute(tmp_path, monkeypatch):
    """轮转晚于缓存写盘 → 返回窗口起点（触发回算）。

    构造：缓存写于 2 小时前，轮转发生在 1 小时前 → 轮转更晚。
    """
    cache = _mk(tmp_path, rotate_delta_hours=-1, win_start="2026-10-13",
                cache_age_hours=2)
    _patch_cfg(monkeypatch, tmp_path)
    assert _rotation_cutoff_after(cache) == "2026-10-13"


def test_rotation_before_cache_no_recompute(tmp_path, monkeypatch):
    """轮转早于缓存写盘 → 缓存已是新价，不回算。

    构造：轮转发生在 2 小时前，缓存写于 1 小时前 → 缓存更晚。
    """
    cache = _mk(tmp_path, rotate_delta_hours=-2, win_start="2026-10-08",
                cache_age_hours=1)
    _patch_cfg(monkeypatch, tmp_path)
    assert _rotation_cutoff_after(cache) is None


def test_missing_rotation_state_no_recompute(tmp_path, monkeypatch):
    cache = _mk(tmp_path, None)
    _patch_cfg(monkeypatch, tmp_path)
    assert _rotation_cutoff_after(cache) is None


def test_missing_cache_file_no_recompute(tmp_path, monkeypatch):
    _patch_cfg(monkeypatch, tmp_path)
    assert _rotation_cutoff_after(tmp_path / "nope.pkl") is None
