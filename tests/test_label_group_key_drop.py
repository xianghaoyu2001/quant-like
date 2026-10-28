# -*- coding: utf-8 -*-
"""2026-10-28 事故回归：标签分组键 / 标签终点元数据。

背景（020803 事故）：把 f_industry_code 放进 drop_features 后，旧实现先物理
删列、再做行业中性化 —— 中性化块因"列不存在"静默跳过，目标从
ret_fwd_ind_neutral 退回 ret_fwd_excess，二值化分组也退化成全市场；训练
"成功"且指标还写着 label_industry_neutral=True。本文件锁两件事：
  ① drop_features 含 f_industry_code 时：中性化必须照常执行（目标正确），
     且该列不能作为特征进模型；
  ② label_terminal_date 早于 train_end 的脏元数据必须被拒绝（回测防前视）。
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from aiq.data.sqlite_store import SqliteStore
from aiq.ml.registry import resolve_model_path
from aiq.pipeline.train import _split_late_drop, _validated_label_terminal

DATA_VERSION = "v1"
_DATES = pd.bdate_range("2025-01-02", periods=260).strftime("%Y-%m-%d").tolist()


def _sine_bars() -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    rng = np.random.default_rng(11)
    for i in range(16):
        sym = f"6001{i:02d}"
        period = 8 + i
        rets = 0.03 * np.sin(2 * np.pi * np.arange(len(_DATES)) / period + i) \
            + rng.normal(0, 0.002, len(_DATES))
        price = 20 * np.cumprod(1 + rets)
        out[sym] = pd.DataFrame({
            "symbol": sym, "trade_date": _DATES,
            "open": price * 0.999, "high": price * 1.01, "low": price * 0.99,
            "close": price, "volume": rng.uniform(1e6, 5e6, len(_DATES)),
            "amount": None,
            "limit_up": price * 1.1, "limit_down": price * 0.9, "suspended": 0,
        })
    idx_ret = 0.004 * np.sin(2 * np.pi * np.arange(len(_DATES)) / 30)
    idx = 4000 * np.cumprod(1 + idx_ret)
    out["000300"] = pd.DataFrame({
        "symbol": "000300", "trade_date": _DATES,
        "open": idx * 0.999, "high": idx * 1.005, "low": idx * 0.995,
        "close": idx, "volume": 1e9, "amount": None,
        "limit_up": None, "limit_down": None, "suspended": 0,
    })
    return out


@pytest.fixture
def ind_store(tmp_path) -> SqliteStore:
    """16 只股票都在同一行业（行业数据齐全，f_industry_code 才会生成）。"""
    store = SqliteStore(tmp_path / "test.db")
    for df in _sine_bars().values():
        store.upsert_bars(df.to_dict("records"), DATA_VERSION)
    for sym in [s for s in _sine_bars() if s != "000300"]:
        store.execute(
            "INSERT INTO instrument(symbol, name, board, is_st, status, industry) "
            "VALUES(?,?,?,?,?,?)", (sym, f"股{sym}", sym[:3], 0, "active", "银行"))
    return store


def _cfg(tmp_path, *, drop_industry: bool) -> dict:
    return {
        "paths": {"data_dir": str(tmp_path), "db_file": "test.db"},
        "ml": {
            "label_h": 5, "label_threshold": 0.03,
            "label_industry_neutral": True, "label_min_group": 5,
            # binary_median 才会把 median_group（分组键）写进注册指标
            "fit_labels": "binary_median",
            "train_years": 5, "train_min_bars": 100, "min_bars": 50,
            "history_min_bars": 50, "n_seeds": 1,
            "sample_decay_halflife_days": 0,
            "calibrate_prob": False, "monotone_caps": False,
            "engine": "lightgbm", "use_ranker": False, "cv_folds": 2,
            "ensemble": [], "auto_ensemble_k": 1, "refit_full": True,
            "min_auc": 0.50, "min_best_iteration": 1,
            "min_ic": -1.0, "min_test_days": 0,
            "drop_features_extra": (["f_industry_code"] if drop_industry else []),
            "tune": {"enabled": False},
            "lgb_params": {
                "n_estimators": 200, "learning_rate": 0.1, "num_leaves": 15,
                "min_child_samples": 10, "feature_fraction": 0.9,
                "bagging_fraction": 0.9, "bagging_freq": 1,
                "lambda_l1": 0.1, "lambda_l2": 0.1,
                "early_stopping_rounds": 50, "seed": 42,
            },
        },
        "backtest": {"commission_rate": 0.00025, "stamp_tax_rate": 0.0005,
                     "slippage": 0.001},
    }


# ---------------------------------------------------------------------------
# ① 纯函数
# ---------------------------------------------------------------------------
def test_split_late_drop_keeps_label_group_key():
    now, late = _split_late_drop(["f_industry_code", "f_lhb_net", "f_gap_1"])
    assert late == ["f_industry_code"]
    assert now == ["f_lhb_net", "f_gap_1"]
    assert _split_late_drop([]) == ([], [])
    assert _split_late_drop(["f_gap_1"]) == (["f_gap_1"], [])


def test_validated_label_terminal_rejects_impossible_value():
    # 生产脏值：比 train_end 早 5 个月
    assert _validated_label_terminal("2025-06-27", "2025-11-20") == "unknown"
    assert _validated_label_terminal("2025-11-20", "2025-11-20") == "unknown"
    # 正常：标签终点晚于 train_end
    assert _validated_label_terminal("2025-12-19", "2025-11-20") == "2025-12-19"
    assert _validated_label_terminal("unknown", "2025-11-20") == "unknown"


def test_walk_forward_ignores_dirty_label_terminal():
    from aiq.ml.walk_forward import _model_label_terminal
    dirty = {"model_version": "x", "train_end_date": "2025-11-20",
             "metrics": {"label_terminal_date": "2025-06-27"}}
    assert _model_label_terminal(dirty) is None
    ok = {"model_version": "y", "train_end_date": "2025-11-20",
          "metrics": {"label_terminal_date": "2025-12-19"}}
    assert _model_label_terminal(ok) == "2025-12-19"


# ---------------------------------------------------------------------------
# ② 端到端：drop f_industry_code 时目标仍必须是行业中性
# ---------------------------------------------------------------------------
def _train_and_load(cfg, store):
    from aiq.pipeline.train import run_training
    ver = run_training(cfg)
    assert ver and not str(ver).startswith("skipped"), f"训练失败/跳过: {ver}"
    row = store.query_one(
        "SELECT path, metrics_json FROM model_registry WHERE model_version=?",
        (ver,))
    met = json.loads(row["metrics_json"])
    art = joblib.load(resolve_model_path(row["path"], cfg["paths"]["data_dir"]))
    return ver, met, art


def test_drop_industry_id_keeps_industry_neutral_target(ind_store, tmp_path):
    """核心回归：drop f_industry_code 不能把行业中性化一起关掉。"""
    cfg = _cfg(tmp_path, drop_industry=True)
    ver, met, art = _train_and_load(cfg, ind_store)

    assert met.get("target_col") == "ret_fwd_ind_neutral", (
        f"目标被静默退回 {met.get('target_col')}（020803 事故复现）")
    assert met.get("label_industry_neutral") is True
    mg = met.get("median_group") or {}
    assert mg.get("keys") == ["date", "f_industry_code"], (
        f"二值化分组退化: {mg.get('keys')}")
    assert "f_industry_code" not in (art.get("cols") or []), (
        "drop_features 意图未生效：f_industry_code 仍作为特征进模型")


def test_without_drop_industry_id_is_a_feature(ind_store, tmp_path):
    """对照组：不 drop 时 f_industry_code 会作为特征（且目标同样是行业中性）。"""
    cfg = _cfg(tmp_path, drop_industry=False)
    ver, met, art = _train_and_load(cfg, ind_store)
    assert met.get("target_col") == "ret_fwd_ind_neutral"
    assert "f_industry_code" in (art.get("cols") or [])
