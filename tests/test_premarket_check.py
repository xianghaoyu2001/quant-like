# -*- coding: utf-8 -*-
"""开盘前自检：现役模型检查回归（2026-10-28 假告警 + 检查升级）。

事故：注册表里存在相对路径（训练进程 cwd=data_dir 时写入 "models/x.joblib"）
及历史遗留的非法绝对路径；旧 c_models 直接 Path(path).exists()，从别的 CWD
跑就把这些模型判成"缺失文件"，每天发假告警邮件。
本测试锁：①相对路径按 data_dir 解析；②真缺失才报且带版本号；③无法加载要报。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import joblib
import pytest

import aiq.config
from aiq.data.sqlite_store import SqliteStore
from aiq.features.pipeline import FEATURE_CONTRACT_VERSION


def _load_checker():
    p = Path(__file__).resolve().parent.parent / "scripts" / "premarket_check.py"
    spec = importlib.util.spec_from_file_location("_t_premarket_check", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _artifact(path: Path, cv: str = FEATURE_CONTRACT_VERSION) -> None:
    """写一个能被 joblib 加载的最小模型工件（结构校验用）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": {"dummy": True}, "cols": ["f_x"],
                 "feature_contract_version": cv}, path)


def _seed_registry(db_path: Path, rows: list[dict]) -> None:
    s = SqliteStore(db_path)
    for r in rows:
        s.register_model({
            "model_version": r["model_version"], "kind": "lgb",
            "path": r["path"], "trained_at": r.get("trained_at", "2026-10-28T00:00:00"),
            "params_json": "{}", "metrics_json": "{}",
            "train_end_date": "2025-11-20", "regime": None, "profile": "main",
        }, keep_active=1)


@pytest.fixture
def _cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(
        aiq.config, "load_config",
        lambda: {"paths": {"data_dir": str(tmp_path), "db_file": "aiq.db"}})
    return tmp_path


def test_c_models_resolves_relative_path(_cfg):
    """相对路径 models/x.joblib（相对 data_dir）不应被判缺失。"""
    data = _cfg
    _artifact(data / "models" / "lgb_ok.joblib")
    _seed_registry(data / "aiq.db", [
        {"model_version": "m_rel", "path": "models/lgb_ok.joblib"},
    ])
    checker = _load_checker()
    ok, detail = checker.c_models()
    assert ok, detail
    assert "缺失文件" not in detail


def test_c_models_reports_truly_missing(_cfg):
    data = _cfg
    _artifact(data / "models" / "lgb_ok.joblib")
    _seed_registry(data / "aiq.db", [
        {"model_version": "m_ok", "path": "models/lgb_ok.joblib",
         "trained_at": "2026-10-28T00:00:02"},
        {"model_version": "m_gone", "path": "models/lgb_gone.joblib",
         "trained_at": "2026-10-28T00:00:01"},
    ])
    checker = _load_checker()
    ok, detail = checker.c_models()
    assert not ok
    assert "缺失文件" in detail
    assert "m_gone" in detail, f"detail 应带缺失版本号: {detail}"


def test_c_models_reports_unloadable_file(_cfg):
    """文件在但加载失败 → 必须报出来（旧实现只看存在会漏）。"""
    data = _cfg
    p = data / "models" / "lgb_bad.joblib"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"not-a-joblib-file")
    _seed_registry(data / "aiq.db", [
        {"model_version": "m_bad", "path": "models/lgb_bad.joblib"},
    ])
    checker = _load_checker()
    ok, detail = checker.c_models()
    assert not ok
    assert "无法加载" in detail
    assert "m_bad" in detail
