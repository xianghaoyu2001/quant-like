"""IC 评估超额收益 + ICIR + 目标列与训练同源测试（P0-7 / P1-3）。"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from aiq.pipeline.auto import compute_ic, model_target_col, should_retrain


def _seed_ic_data(store, n_days: int = 30, n_stocks: int = 40,
                  flip_half: bool = False) -> None:
    """构造预测分与截面收益排序相关的数据。

    flip_half=True 时后 15 天预测方向反转（IC 均值小、波动大，测 ICIR 触发）。
    """
    rng = np.random.default_rng(42)
    dv = "v1"
    dates = pd.bdate_range("2024-01-02", periods=n_days + 6).strftime("%Y-%m-%d").tolist()
    syms = [f"600{100 + i}" for i in range(n_stocks)]
    ret = np.linspace(0.001, 0.01, n_stocks)     # 高分股收益更高
    bars = []
    preds = []
    for j, d in enumerate(dates):
        for i, s in enumerate(syms):
            close = 10.0 * (1 + ret[i]) ** (j + 1)
            bars.append({"symbol": s, "trade_date": d, "open": close, "high": close,
                         "low": close, "close": close, "volume": 1000, "amount": None,
                         "limit_up": close * 1.1, "limit_down": close * 0.9,
                         "suspended": 0})
        if j < n_days:
            sign = -1.0 if (flip_half and j >= n_days // 2) else 1.0
            for i, s in enumerate(syms):
                preds.append({"symbol": s, "date": d, "model_version": "m1",
                              "score": float(ret[i] * sign + rng.normal(0, 0.001)),
                              "rank": 0})
    store.upsert_bars(bars, dv)
    store.executemany(
        "INSERT INTO prediction(symbol, date, model_version, score, rank) "
        "VALUES(?,?,?,?,?)",
        [(p["symbol"], p["date"], p["model_version"], p["score"], 0) for p in preds])


def _register(store, model_version: str = "m1", metrics: dict | None = None) -> None:
    from aiq.common.timezone import now
    store.register_model({
        "model_version": model_version, "kind": "lgb", "path": "models/lgb_m1.joblib",
        "trained_at": now().isoformat(), "params_json": "{}",
        "metrics_json": json.dumps(metrics or {}),
        "train_end_date": "2024-03-01",
    })


def test_ic_structure(store):
    _seed_ic_data(store)
    ic = compute_ic(store, "m1")
    assert ic is not None
    # target_col 是 P1-3 新增的"目标列可追溯"字段
    assert set(ic) == {"ic_mean", "ic_std", "icir", "n_days", "target_col"}
    assert ic["target_col"] == "ret_fwd_excess"     # 未注册 → 旧口径回退
    assert ic["ic_mean"] > 0.5                  # 预测与收益排序正相关
    assert ic["icir"] > 0.5
    assert ic["n_days"] >= 20


def test_icir_low_triggers_retrain(store, tmp_path):
    """IC 均值尚可但 ICIR 低（方向不稳）时触发自训练。"""
    _seed_ic_data(store, flip_half=True)
    _register(store)
    cfg = {"ml": {"label_h": 5, "ic_retrain_threshold": 0.02,
                  "icir_retrain_threshold": 0.15}}
    need, reason = should_retrain(store, cfg)
    assert need is True
    assert "ICIR" in reason


def test_ic_good_no_retrain(store, tmp_path):
    _seed_ic_data(store)
    _register(store)
    cfg = {"ml": {"label_h": 5, "ic_retrain_threshold": 0.02,
                  "icir_retrain_threshold": 0.15}}
    need, reason = should_retrain(store, cfg)
    assert need is False
    assert "正常" in reason


# ---------------- P1-3：IC 监控目标列必须与训练目标同源 ----------------

def _seed_industry_split_data(store, n_days: int = 30, n_per_ind: int = 20) -> None:
    """两个行业：A 行业整体收益/打分都高，行业**内部**排序与打分无关。

    - 市场（全市场去均值）口径：行业间差异被当成信号 → IC 高（虚高）
    - 行业（行业内去均值）口径：行业间差异被剔除 → IC ≈ 0
    这正是"compute_ic 用 ret_fwd_excess 评一个行业中性模型"时的系统性错配。
    """
    rng = np.random.default_rng(11)
    dv = "v1"
    dates = pd.bdate_range("2024-01-02", periods=n_days + 6).strftime("%Y-%m-%d").tolist()
    ind_map = {}
    bars, preds = [], []
    for ind, base, score_base in (("A", 0.012, 1.0), ("B", -0.002, 0.0)):
        for i in range(n_per_ind):
            sym = f"600{len(bars):04d}"
            ind_map[sym] = ind
            rets = base + rng.normal(0, 0.004, len(dates))
            close = 10.0 * np.cumprod(1 + rets)
            for j, d in enumerate(dates):
                bars.append({"symbol": sym, "trade_date": d, "open": close[j],
                             "high": close[j], "low": close[j], "close": close[j],
                             "volume": 1000, "amount": None,
                             "limit_up": close[j] * 1.1, "limit_down": close[j] * 0.9,
                             "suspended": 0})
                if j < n_days:
                    preds.append({"symbol": sym, "date": d, "model_version": "m2",
                                  "score": float(score_base + rng.normal(0, 0.3)),
                                  "rank": 0})
    store.upsert_bars(bars, dv)
    store.executemany(
        "INSERT INTO prediction(symbol, date, model_version, score, rank) "
        "VALUES(?,?,?,?,?)",
        [(p["symbol"], p["date"], p["model_version"], p["score"], 0) for p in preds])
    store.executemany(
        "INSERT OR REPLACE INTO instrument(symbol, name, board, industry) "
        "VALUES(?,?,?,?)",
        [(s, s, s[:3], ind) for s, ind in ind_map.items()])


def test_compute_ic_uses_model_target_col_from_registry(store):
    """模型注册了 target_col=ret_fwd_ind_neutral → IC 必须按行业内去均值算。"""
    _seed_industry_split_data(store)
    _register(store, "m2", {"target_col": "ret_fwd_ind_neutral"})
    assert model_target_col(store, "m2") == "ret_fwd_ind_neutral"

    ic_ind = compute_ic(store, "m2")                      # 从 metrics 读目标列
    assert ic_ind is not None and ic_ind["target_col"] == "ret_fwd_ind_neutral"
    assert abs(ic_ind["ic_mean"]) < 0.20, (
        f"行业内去均值后行业间差异不应再贡献 IC，实际 {ic_ind['ic_mean']:.3f}")

    # 对照：旧口径（全市场去均值）把行业间差异当信号 → 显著更高
    ic_mkt = compute_ic(store, "m2", target_col="ret_fwd_excess")
    assert ic_mkt is not None and ic_mkt["target_col"] == "ret_fwd_excess"
    assert ic_mkt["ic_mean"] > ic_ind["ic_mean"] + 0.2, (
        f"市场口径应显著虚高：ind={ic_ind['ic_mean']:.3f} vs mkt={ic_mkt['ic_mean']:.3f}")


def test_model_target_col_falls_back_for_unregistered_model(store):
    assert model_target_col(store, "not-exist") == "ret_fwd_excess"
    _register(store, "m3", {})
    assert model_target_col(store, "m3") == "ret_fwd_excess"
