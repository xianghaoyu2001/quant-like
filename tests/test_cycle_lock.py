"""周期编排两个 P0 的回归测试（2026-10-22 审计 E §4，P0-2 / P0-4）。

P0-2 周期锁无超时/无心跳：原 `_acquire_cycle_lock` 只判"PID 还活着吗"，
一个活着但卡死的 cycle 会让之后所有周期秒退且无告警（生产实锤：
`data/cycle.lock`=40972、`cycle_progress` 停在 pct=8，人工 12 分钟后才止血）。
现在锁文件为 JSON {"pid","cycle_id","phase","started_at","heartbeat"}，兼容旧
格式纯 pid 文本；锁龄（心跳）超过 `schedule.cycle_lock_ttl_minutes`（缺省 45）
即判僵尸锁并抢占（记 WARNING）；每阶段/每次进度写入刷新心跳；
`skip_overlap` 必须落 `cycle_log`（status="skip_overlap"）。

P0-4 ML 失败静默降级：`stages/ml.py` 非致命异常只 warning 就继续 →
predictions 空 → 聚合照跑 → `apply_risk_rules` 只遍历 recs → 持仓风控失明，
而 cycle_log 仍记 ok。`run_cycle` 在 `run_stages` 之后做不变量校验并置 error。
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta

import pandas as pd

import aiq.pipeline.cycle as cyc
import aiq.pipeline.stages as stages_mod
from aiq.common.timezone import now as now_cn
from aiq.pipeline.stages import Stage


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def _cfg(tmp_path, ttl: float = 45.0) -> dict:
    return {"paths": {"data_dir": str(tmp_path)},
            "schedule": {"cycle_lock_ttl_minutes": ttl}}


def _lock_file(tmp_path):
    return tmp_path / "cycle.lock"


def _write_json_lock(tmp_path, pid: int, heartbeat_min_ago: float = 0.0,
                     phase: str = "特征", cycle_id: str = "cyc_other") -> None:
    ref = now_cn()
    hb = ref - timedelta(minutes=heartbeat_min_ago)
    _lock_file(tmp_path).write_text(json.dumps({
        "pid": pid, "cycle_id": cycle_id, "phase": phase,
        "started_at": hb.isoformat(), "heartbeat": hb.isoformat(),
    }, ensure_ascii=False), encoding="utf-8")


class _FakeStore:
    """只记录 log_cycle（run_cycle 收尾落库的可观测点）。"""

    def __init__(self) -> None:
        self.cycles: list[tuple] = []

    def log_cycle(self, *args, **kwargs) -> None:  # noqa: D401
        self.cycles.append((args, kwargs))


def _stub_run_cycle(monkeypatch, tmp_path, cfg: dict, store, stages: list):
    """把 run_cycle 的外部依赖（配置/库/provider/网络/校验/stage 表）全部打桩。"""
    monkeypatch.setattr(cyc, "load_config", lambda: cfg)
    monkeypatch.setattr(cyc, "_store", lambda _cfg: store)
    monkeypatch.setattr(cyc, "DataProvider", lambda: None)
    monkeypatch.setattr(cyc, "set_network_guard", lambda *a, **k: None)

    class _ValidateStub:
        def run(self, ctx):  # 校验通过（不 skip）
            ctx.skip = ""

    monkeypatch.setattr(stages_mod, "ValidateStage", _ValidateStub)
    monkeypatch.setattr(stages_mod, "STAGES", [_ValidateStub()] + stages)


# ---------------------------------------------------------------------------
# P0-2：锁 TTL / 心跳 / 兼容旧格式
# ---------------------------------------------------------------------------
def test_live_lock_not_stolen(tmp_path, monkeypatch):
    """活锁（PID 存活 + 心跳新鲜）不被抢占，锁内容不被改写。"""
    cfg = _cfg(tmp_path)
    _write_json_lock(tmp_path, pid=424242, heartbeat_min_ago=1)
    monkeypatch.setattr(cyc, "_pid_alive", lambda _pid: True)
    try:
        assert cyc._acquire_cycle_lock(cfg, "cyc_new") is False
        st = cyc._read_cycle_lock(_lock_file(tmp_path))
        assert st["pid"] == 424242, "活锁被改写了"
        assert st["cycle_id"] == "cyc_other"
    finally:
        # 未获取到锁时线程锁已被释放；这里兜底避免污染后续测试
        try:
            cyc._cycle_thread_lock.release()
        except RuntimeError:
            pass


def test_zombie_lock_stealable(tmp_path, monkeypatch, caplog):
    """僵尸锁（PID 存活但心跳停 > TTL）可抢占，并记 WARNING。"""
    cfg = _cfg(tmp_path, ttl=45)
    _write_json_lock(tmp_path, pid=424242, heartbeat_min_ago=120, phase="特征")
    monkeypatch.setattr(cyc, "_pid_alive", lambda _pid: True)
    try:
        with caplog.at_level("WARNING"):
            assert cyc._acquire_cycle_lock(cfg, "cyc_new") is True
        assert any("僵尸周期锁抢占" in r.message for r in caplog.records), \
            "抢占僵尸锁必须留 WARNING（生产需要可观测）"
        st = cyc._read_cycle_lock(_lock_file(tmp_path))
        assert st["pid"] == os.getpid()
        assert st["cycle_id"] == "cyc_new"
        assert st["legacy"] is False
        assert cyc._dt_age_minutes(st["heartbeat"], now_cn()) < 1
    finally:
        cyc._release_cycle_lock(cfg)
    assert not _lock_file(tmp_path).exists()


def test_dead_pid_lock_stealable(tmp_path, monkeypatch):
    """PID 已死（含旧格式纯 pid）→ 直接抢占。"""
    cfg = _cfg(tmp_path)
    _lock_file(tmp_path).write_text("424242", encoding="utf-8")   # 旧格式
    monkeypatch.setattr(cyc, "_pid_alive", lambda _pid: False)
    try:
        assert cyc._acquire_cycle_lock(cfg, "cyc_new") is True
        st = cyc._read_cycle_lock(_lock_file(tmp_path))
        assert st["pid"] == os.getpid()
    finally:
        cyc._release_cycle_lock(cfg)


def test_legacy_pid_text_readable(tmp_path, monkeypatch):
    """旧格式纯 pid 文本必须可读：活 pid 仍阻塞、锁龄按文件 mtime 计。"""
    cfg = _cfg(tmp_path)
    _lock_file(tmp_path).write_text("424242\n", encoding="utf-8")
    monkeypatch.setattr(cyc, "_pid_alive", lambda _pid: True)
    try:
        st = cyc._read_cycle_lock(_lock_file(tmp_path))
        assert st["legacy"] is True
        assert st["pid"] == 424242
        assert st["heartbeat"] is not None, "旧格式应回退到 mtime 作为心跳"
        assert cyc._acquire_cycle_lock(cfg, "cyc_new") is False
        assert cyc._read_cycle_lock(_lock_file(tmp_path))["pid"] == 424242
    finally:
        try:
            cyc._cycle_thread_lock.release()
        except RuntimeError:
            pass


def test_legacy_pid_text_zombie_stealable(tmp_path, monkeypatch):
    """旧格式 + 活 PID 但文件 mtime 早已超 TTL → 僵尸锁，可抢占。"""
    cfg = _cfg(tmp_path, ttl=45)
    _lock_file(tmp_path).write_text("424242", encoding="utf-8")
    _old = (datetime.now() - timedelta(minutes=180)).timestamp()
    os.utime(_lock_file(tmp_path), (_old, _old))
    monkeypatch.setattr(cyc, "_pid_alive", lambda _pid: True)
    try:
        assert cyc._acquire_cycle_lock(cfg, "cyc_new") is True
        assert cyc._read_cycle_lock(_lock_file(tmp_path))["pid"] == os.getpid()
    finally:
        cyc._release_cycle_lock(cfg)


def test_heartbeat_refresh_keeps_started_at(tmp_path):
    """心跳刷新：heartbeat 前进、phase 更新、started_at 不变（锁龄起点稳定）。"""
    cfg = _cfg(tmp_path)
    try:
        assert cyc._acquire_cycle_lock(cfg, "cyc_hb") is True
        st0 = cyc._read_cycle_lock(_lock_file(tmp_path))
        data = json.loads(_lock_file(tmp_path).read_text(encoding="utf-8"))
        data["heartbeat"] = (now_cn() - timedelta(minutes=30)).isoformat()
        _lock_file(tmp_path).write_text(json.dumps(data), encoding="utf-8")
        cyc._heartbeat_cycle_lock(cfg, "ML 推理")
        st1 = cyc._read_cycle_lock(_lock_file(tmp_path))
        assert cyc._dt_age_minutes(st1["heartbeat"], now_cn()) < 1
        assert st1["started_at"] == st0["started_at"]
        assert st1["phase"] == "ML 推理"
    finally:
        cyc._release_cycle_lock(cfg)


def test_heartbeat_stage_beats_each_stage(tmp_path):
    """_HeartbeatStage 在每个阶段进入/结束时各刷新一次心跳（run_stages 语义不变）。"""
    cfg = _cfg(tmp_path)
    beats: list[str] = []

    class _S(Stage):
        name = "阶段X"

        def run(self, ctx):
            return None

    try:
        assert cyc._acquire_cycle_lock(cfg, "cyc_stage") is True
        wrapped = cyc._HeartbeatStage(
            _S(), lambda ph: (beats.append(ph), cyc._heartbeat_cycle_lock(cfg, ph)))
        assert wrapped.name == "阶段X"
        assert wrapped.fatal is False
        wrapped.run(object())
        assert beats == ["阶段X", "阶段X"]
        assert cyc._read_cycle_lock(_lock_file(tmp_path))["phase"] == "阶段X"
    finally:
        cyc._release_cycle_lock(cfg)


def test_skip_overlap_writes_cycle_log(tmp_path, monkeypatch):
    """skip_overlap 必须落 cycle_log（status="skip_overlap"），不再只覆盖 progress。"""
    store = _FakeStore()
    cfg = _cfg(tmp_path)
    _stub_run_cycle(monkeypatch, tmp_path, cfg, store, stages=[])
    monkeypatch.setattr(cyc, "_acquire_cycle_lock", lambda *a, **k: False)
    res = cyc.run_cycle(now=datetime(2026, 9, 30, 13, 1), force=True)
    assert res["status"] == "skip_overlap"
    assert len(store.cycles) == 1, "skip_overlap 未写 cycle_log"
    args, _kwargs = store.cycles[0]
    assert args[0] == res["cycle_id"]
    assert args[5] == "skip_overlap"


# ---------------------------------------------------------------------------
# P0-4：ML 静默降级的不变量兜底
# ---------------------------------------------------------------------------
class _FeatOk(Stage):
    name = "特征"
    fatal = True

    def run(self, ctx):
        ctx.features = pd.DataFrame({"symbol": ["600000"], "date": ["2026-09-30"]})


class _MlOk(Stage):
    name = "ML 推理"

    def run(self, ctx):
        ctx.predictions = {"600000": 0.42}


class _MlBroken(Stage):
    """模拟 stages/ml.py 的非致命异常：只抛普通异常 → run_stages 降级继续。"""

    name = "ML 推理"
    fatal = False

    def run(self, ctx):
        raise RuntimeError("sqlite3.OperationalError: database is locked")


class _FeatEmpty(Stage):
    name = "特征"
    fatal = True

    def run(self, ctx):
        ctx.features = None


def test_ml_silent_failure_becomes_error(tmp_path, monkeypatch):
    """ML 非致命异常致 predictions 空 → 周期必须 error（不得静默 ok）。"""
    store = _FakeStore()
    cfg = _cfg(tmp_path)
    _stub_run_cycle(monkeypatch, tmp_path, cfg, store,
                    stages=[_FeatOk(), _MlBroken()])
    res = cyc.run_cycle(now=datetime(2026, 9, 30, 13, 1), force=True)
    assert res["status"] == "error"
    assert "predictions 为空" in (res.get("error") or "")
    assert store.cycles and store.cycles[0][0][5] == "error"


def test_empty_features_becomes_error(tmp_path, monkeypatch):
    """特征为空（未抛异常的兜底路径）→ 周期必须 error。"""
    store = _FakeStore()
    cfg = _cfg(tmp_path)
    _stub_run_cycle(monkeypatch, tmp_path, cfg, store,
                    stages=[_FeatEmpty(), _MlOk()])
    res = cyc.run_cycle(now=datetime(2026, 9, 30, 13, 1), force=True)
    assert res["status"] == "error"
    assert "特征为空" in (res.get("error") or "")
    assert store.cycles and store.cycles[0][0][5] == "error"


def test_healthy_cycle_still_ok(tmp_path, monkeypatch):
    """不变量不得误伤正常周期：特征/预测都有 → ok 且落 cycle_log=ok。"""
    store = _FakeStore()
    cfg = _cfg(tmp_path)
    _stub_run_cycle(monkeypatch, tmp_path, cfg, store,
                    stages=[_FeatOk(), _MlOk()])
    res = cyc.run_cycle(now=datetime(2026, 9, 30, 13, 1), force=True)
    assert res["status"] == "ok"
    assert store.cycles and store.cycles[0][0][5] == "ok"
    assert not _lock_file(tmp_path).exists(), "正常周期结束必须释放锁"
