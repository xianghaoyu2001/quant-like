# -*- coding: utf-8 -*-
"""缩放器对全 NaN / 零方差列的修复（2026-10-26，Codex 特征审计）。

## 问题

sklearn 的 `StandardScaler.partial_fit` 对**全 NaN 列**产出 `mean_=nan`、
`var_=nan`（对零方差列则 `scale_=0`）。之后 `transform` 恒 NaN（或除零），
事件列在 scaled 空间填 0 后变成常数 → 树分裂 gain 恒 0。

审计实测：在役主板 artifact 的 `f_lhb_net` / `f_lhb_buy` 两列
mean=nan、var=nan、gain=0 —— 等于这两个特征从未参与模型，
但注册表与特征清单里都列着它们。

## 修复

`_sanitize_scaler(scaler, cols)`：把无效列置 identity（mean=0, scale=1）。
本测试锁定：修复后这两列 transform 出有限值、且常数输入映射到 0。
"""
from __future__ import annotations

import numpy as np
import pytest


def test_sanitize_scaler_fixes_all_nan_column():
    """全 NaN 列：修复前 transform 出 NaN，修复后 identity（0）。"""
    from sklearn.preprocessing import StandardScaler

    from aiq.ml.lgb_model import _sanitize_scaler

    X = np.array([[1.0, np.nan],
                  [2.0, np.nan],
                  [3.0, np.nan]], dtype="float64")
    cols = ["f_ok", "f_lhb_net"]
    sc = StandardScaler()
    with np.errstate(invalid="ignore", divide="ignore"):
        sc.partial_fit(X)

    # 旧行为：第二列统计量是 NaN
    assert np.isnan(sc.mean_[1]), "前提：sklearn 对全 NaN 列给 NaN 均值"
    with np.errstate(invalid="ignore", divide="ignore"):
        old = sc.transform(np.array([[2.5, 0.0]], dtype="float64"))
    assert np.isnan(old[0, 1]), "前提：旧实现 transform 出 NaN"

    # 修复
    bad = _sanitize_scaler(sc, cols)
    assert bad == ["f_lhb_net"], f"应识别出 f_lhb_net，实际 {bad}"
    assert sc.mean_[1] == 0.0 and sc.var_[1] == 1.0

    new = sc.transform(np.array([[2.5, 0.0]], dtype="float64"))
    assert np.isfinite(new).all(), "修复后必须全是有限值"
    # identity：原始 0 → scaled 0（事件列"无事件"的语义基准）
    assert new[0, 1] == pytest.approx(0.0, abs=1e-12)


def test_sanitize_scaler_handles_zero_variance_column():
    """零方差列（常数列）：修复前 scale_=0 → 除零。"""
    from sklearn.preprocessing import StandardScaler

    from aiq.ml.lgb_model import _sanitize_scaler

    X = np.array([[5.0, 1.0],
                  [5.0, 2.0],
                  [5.0, 3.0]], dtype="float64")
    cols = ["f_const", "f_ok"]
    sc = StandardScaler()
    with np.errstate(invalid="ignore", divide="ignore"):
        sc.partial_fit(X)
    bad = _sanitize_scaler(sc, cols)
    assert "f_const" in bad
    with np.errstate(invalid="ignore", divide="ignore"):
        out = sc.transform(X)
    assert np.isfinite(out).all(), "零方差列修复后不能出现 inf/nan"


def test_sanitize_scaler_noop_when_all_valid():
    """全部有效时不改动任何统计量。"""
    from sklearn.preprocessing import StandardScaler

    from aiq.ml.lgb_model import _sanitize_scaler

    X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    sc = StandardScaler().fit(X)
    before = (sc.mean_.copy(), sc.var_.copy())
    bad = _sanitize_scaler(sc, ["a", "b"])
    assert bad == []
    assert np.array_equal(sc.mean_, before[0])
    assert np.array_equal(sc.var_, before[1])
