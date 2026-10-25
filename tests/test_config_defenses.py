"""P2-35 回归锁：配置层三道防线必须有测试。

背景（2026-10-25 审查）：这些防线历史上救过场（重复键曾两次导致整段配置丢失），
但在 tests/ 里**零命中**——防线本身没有测试，就等于靠"还没坏"在守。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from aiq.config import _UniqueKeyLoader
from aiq.config_schema import validate_config

REPO_CFG = Path("config/config.yaml")


def _load(text: str):
    return yaml.load(text, Loader=_UniqueKeyLoader)


def _base() -> dict:
    return yaml.safe_load(REPO_CFG.read_text(encoding="utf-8"))


def test_duplicate_key_raises():
    """同一层出现重复键必须报错（yaml 默认静默取后者 → 整段配置丢失）。"""
    bad = "ml:\n  label_h: 20\n  label_h: 5\n"
    with pytest.raises(Exception) as ei:
        _load(bad)
    msg = str(ei.value)
    assert "重复" in msg or "duplicate" in msg.lower()


def test_unknown_key_is_warned_not_silent():
    """未知配置键必须进 warnings（我此前踩过：push.weixin_enabled 写了却没进
    schema，被静默丢弃 → 开关完全不生效且无任何提示）。"""
    cfg = _base()
    cfg["push"] = dict(cfg.get("push") or {})
    cfg["push"]["definitely_not_a_real_key_xyz"] = 1
    _norm, warns = validate_config(cfg)
    assert any("definitely_not_a_real_key_xyz" in w for w in warns), (
        f"未知键没有被告警（静默丢弃）: {warns[:5]}")


def test_weixin_enabled_survives_validation():
    """2026-10-24 新增的开关必须被 schema 接受，且值原样保留。"""
    cfg = _base()
    cfg["push"] = dict(cfg.get("push") or {})
    cfg["push"]["weixin_enabled"] = False
    norm, _warns = validate_config(cfg)
    assert norm["push"].get("weixin_enabled") is False, (
        "weixin_enabled 被 schema 丢掉 → 开关不生效（P2-35 复发）")


def test_repo_config_passes_validation_cleanly():
    """版本化配置本身不得产生未知键告警（漂移的哨兵）。"""
    _norm, warns = validate_config(_base())
    unknown = [w for w in warns if "未知配置项" in w]
    assert not unknown, f"repo 配置含未声明键: {unknown}"
