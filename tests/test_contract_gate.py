# -*- coding: utf-8 -*-
"""特征契约版本门（2026-10-27，Codex 验收未闭环项）。

## 审计发现的两个实现缺口

1. **版本字段加载时丢失**：`_load_runtime` 用显式键列表构建 `rt`，
   `feature_contract_version` 没被透传 → `predict` 里 `rt.get()` 恒为 None
   → 版本门成了**空操作**（永远走"旧 artifact"警告，mismatch 分支永不触发）。
2. **只记日志、继续预测**：日志没有牙齿。

## 本测试锁定

- `check_contract` 的三态（ok / missing / mismatch）
- mismatch + strict=True 必须抛 RuntimeError
- `_load_runtime` 必须把 `feature_contract_version` 透传进 `rt`
"""
from __future__ import annotations

import pytest


def test_check_contract_ok():
    from aiq.ml.lgb_model import check_contract
    assert check_contract("2026-10-26", "2026-10-26") == "ok"
    # 当前契约为空（源码未同步常量）→ 无法判定，视作 ok
    assert check_contract("2026-10-26", "") == "ok"


def test_check_contract_missing():
    from aiq.ml.lgb_model import check_contract
    assert check_contract(None, "2026-10-26") == "missing"


def test_check_contract_mismatch_warn_mode():
    """默认 warn：返回 mismatch，不抛。"""
    from aiq.ml.lgb_model import check_contract
    assert check_contract("2025-01-01", "2026-10-26", strict=False) == "mismatch"


def test_check_contract_mismatch_strict_raises():
    """strict=True：必须硬失败（审计要求"检查要有牙齿"）。"""
    from aiq.ml.lgb_model import check_contract
    with pytest.raises(RuntimeError, match="特征契约版本不一致"):
        check_contract("2025-01-01", "2026-10-26", strict=True)


def test_load_runtime_passes_through_contract_version():
    """`_load_runtime` 必须透传该字段（否则版本门恒为 None = 空操作）。"""
    import aiq.ml.lgb_model as M
    src = M.__loader__.get_source(M.__name__) if hasattr(
        M.__loader__, "get_source") else None
    if src is None:  # 源码不可读时跳过（打包环境）
        pytest.skip("源码不可读")
    # 断言 rt 字典构建处含该键（防回退）
    assert '"feature_contract_version": art.get(' in src, (
        "_load_runtime 的 rt 字典没有透传 feature_contract_version —— "
        "版本门会变成空操作（2026-10-27 审计验收的原始缺陷）")
