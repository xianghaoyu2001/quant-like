# -*- coding: utf-8 -*-
"""开盘前自检：现役模型路径解析回归（2026-10-28 假告警）。

事故：注册表里存在**相对路径**（训练进程 cwd=data_dir 时写入 "models/x.joblib"）
及历史遗留的非法绝对路径；c_models 旧实现直接 Path(path).exists()，从别的 CWD
跑就把这些模型判成"缺失文件"，每天发假告警邮件。
本测试锁：①相对路径能按 data_dir 解析 → 认为存在；②真缺失才报；③detail 带版本号。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

import aiq.config
from aiq.data.sqlite_store import SqliteStore


def _load_checker():
    p = Path(__file__).resolve().parent.parent / "scripts" / "premarket_check.py"
    spec = importlib.util.spec_from_file_location("_t_premarket_check", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _seed_registry(db_path: Path, rows: list[dict]) -> None:
    s = SqliteStore(db_path)
    for r in rows:
        s.register_model({
            "model_version": r["model_version"], "kind": "lgb",
            "path": r["path"], "trained_at": "2026-10-28T00:00:00",
            "params_json": "{}", "metrics_json": "{}",
            "train_end_date": "2025-11-20", "regime": None, "profile": "main",
        }, keep_active=1)


def test_c_models_resolves_relative_path(tmp_path, monkeypatch):
    """相对路径 models/x.joblib（相对 data_dir）不应被判缺失。"""
    data = tmp_path
    (data / "models").mkdir()
    (data / "models" / "lgb_ok.joblib").write_bytes(b"x")
    _seed_registry(data / "aiq.db", [
        {"model_version": "m_rel", "path": "models/lgb_ok.joblib"},
    ])
    checker = _load_checker()
    monkeypatch.setattr(aiq.config, "load_config",
                        lambda: {"paths": {"data_dir": str(data), "db_file": "aiq.db"}})
    ok, detail = checker.c_models()
    assert ok, detail
    assert "缺失文件 0" in detail


def test_c_models_reports_truly_missing(tmp_path, monkeypatch):
    data = tmp_path
    (data / "models").mkdir()
    (data / "models" / "lgb_ok.joblib").write_bytes(b"x")
    _seed_registry(data / "aiq.db", [
        {"model_version": "m_ok", "path": "models/lgb_ok.joblib"},
        {"model_version": "m_gone", "path": "models/lgb_gone.joblib"},
    ])
    checker = _load_checker()
    monkeypatch.setattr(aiq.config, "load_config",
                        lambda: {"paths": {"data_dir": str(data), "db_file": "aiq.db"}})
    ok, detail = checker.c_models()
    assert not ok
    assert "缺失文件" in detail
    assert "m_gone" in detail, f"detail 应带缺失版本号: {detail}"
