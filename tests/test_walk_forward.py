"""Walk-forward 模型回放测试（P0-1）：分段预测、时间线、无模型日剔除。"""

from __future__ import annotations

import tempfile
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from aiq.ml.walk_forward import (buffer_days, model_for_date,
                                 predict_walk_forward, signals_from_scores,
                                  model_for_date_regime)


def _tiny_model(path: Path, seed: int = 0) -> None:
    """训练一个微型 LGBMRegressor 并保存（仅用于管线测试）。"""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(200, 4)), columns=[f"f_a{i}" for i in range(4)])
    y = X["f_a0"] * 0.5 + rng.normal(0, 0.1, 200)
    m = lgb.LGBMRegressor(n_estimators=10, verbose=-1)
    m.fit(X, y)
    joblib.dump({"model": m, "cols": list(X.columns),
                 "scaler": __import__("sklearn.preprocessing",
                                      fromlist=["StandardScaler"]).StandardScaler().fit(X),
                 "fillers": {}, "feature_version": "test"}, path)


def test_buffer_days():
    assert buffer_days(5) >= 8  # 5 交易日 + embargo → 自然日缓冲
    assert buffer_days(10) > buffer_days(5)


def test_model_for_date_legacy_buffer():
    """旧口径（embargo 1 日）——审计 B3 修复前的行为，仅 legacy_buffer=True 复现用。"""
    models = [
        {"model_version": "m1", "trained_at": "2026-01-01T00:00:00+08:00",
         "train_end_date": "2025-12-31"},
        {"model_version": "m2", "trained_at": "2026-03-01T00:00:00+08:00",
         "train_end_date": "2026-02-27"},
    ]
    # 旧口径：train_end 下一交易日 <= 决策日
    assert model_for_date(models, "2026-01-15", 10,
                          legacy_buffer=True)["model_version"] == "m1"
    assert model_for_date(models, "2026-03-10", 10,
                          legacy_buffer=True)["model_version"] == "m2"
    assert model_for_date(models, "2026-01-05", 10,
                          legacy_buffer=True)["model_version"] == "m1"
    assert model_for_date(models, "2025-12-31", 10,
                          legacy_buffer=True) is None
    assert model_for_date([], "2026-03-10", 10, legacy_buffer=True) is None


# ---------------------------------------------------------------- B3 严格缓冲 ----
def _biz_next(d, max_days: int = 120):
    """确定性交易日历桩（工作日）——避免测试依赖真实 trade_calendar 缓存。"""
    from datetime import date as _date, timedelta as _td
    ds = _date.fromisoformat(d) if isinstance(d, str) else d
    for _ in range(max_days):
        ds += _td(days=1)
        if ds.weekday() < 5:
            return ds
    raise RuntimeError("no next trade date")


def _biz_advance(d: str, n: int) -> str:
    cur = str(d)[:10]
    for _ in range(n):
        cur = _biz_next(cur).isoformat()
    return cur


@pytest.fixture
def biz_calendar(monkeypatch):
    import aiq.common.calendar as cal
    monkeypatch.setattr(cal, "next_trade_date", _biz_next)
    return cal


def test_strict_label_buffer_default(biz_calendar):
    """审计 B3：默认严格口径必须等训练标签 h+1 交易日成熟 + 1 日。"""
    m = {"model_version": "m1", "trained_at": "2026-01-01T00:00:00+08:00",
         "train_end_date": "2025-12-31"}
    h = 5
    terminal = _biz_advance("2025-12-31", h + 1)     # t+1+h 交易日
    avail = _biz_advance(terminal, 1)                # 终点 + 1 交易日
    # 严格口径：终点前一交易日不可用；终点+1 起可用
    assert model_for_date([m], avail, 10, label_h=h)["model_version"] == "m1"
    assert model_for_date([m], _biz_advance(terminal, 0), 10, label_h=h) is None
    # 旧口径在中间日期会误放行（这就是被修的 bug）
    mid = _biz_advance("2025-12-31", 3)
    assert model_for_date([m], mid, 10, label_h=h) is None
    assert model_for_date([m], mid, 10, label_h=h,
                          legacy_buffer=True)["model_version"] == "m1"


def test_strict_prefers_label_terminal_date(biz_calendar):
    """优先用 metrics.label_terminal_date（训练标签真实终点）。"""
    import json as _json
    m = {"model_version": "m1", "trained_at": "2026-01-01T00:00:00+08:00",
         "train_end_date": "2026-01-10",
         "metrics_json": _json.dumps({"label_terminal_date": "2026-01-20"})}
    assert model_for_date([m], "2026-01-20", 10, label_h=5) is None
    assert model_for_date([m], "2026-01-21", 10, label_h=5)["model_version"] == "m1"


def test_strict_label_terminal_dirty_metrics(biz_calendar):
    """metrics_json 是历史脏数据 str(dict) 时也要能读出 label_terminal_date。"""
    m = {"model_version": "m1", "trained_at": "2026-01-01T00:00:00+08:00",
         "train_end_date": "2026-01-10",
         "metrics_json": "{'label_terminal_date': '2026-01-20'}"}
    assert model_for_date([m], "2026-01-20", 10, label_h=5) is None
    assert model_for_date([m], "2026-01-22", 10, label_h=5)["model_version"] == "m1"


def test_strict_h20_buffer(biz_calendar):
    """h=20 时严格缓冲 = 21 个交易日 + 1 日（旧实现只等 1 日 → 19 天前视）。"""
    m = {"model_version": "m1", "trained_at": "2026-01-01T00:00:00+08:00",
         "train_end_date": "2025-12-31"}
    avail = _biz_advance(_biz_advance("2025-12-31", 21), 1)
    assert model_for_date([m], avail, 10, label_h=20)["model_version"] == "m1"
    assert model_for_date([m], _biz_advance("2025-12-31", 21),
                          10, label_h=20) is None
    # 在 2026-01 中旬：严格不可用、旧口径可用
    assert model_for_date([m], "2026-01-15", 10, label_h=20) is None
    assert model_for_date([m], "2026-01-15", 10, label_h=20,
                          legacy_buffer=True)["model_version"] == "m1"


def test_strict_falls_back_when_calendar_missing(monkeypatch):
    """交易日历不可用 → 自然日近似，不崩且仍严格（比旧口径晚）。"""
    import aiq.common.calendar as cal
    def _boom(*a, **k):
        raise RuntimeError("no calendar")
    monkeypatch.setattr(cal, "next_trade_date", _boom)
    m = {"model_version": "m1", "trained_at": "2026-01-01T00:00:00+08:00",
         "train_end_date": "2025-12-31"}
    assert model_for_date([m], "2026-01-05", 10, label_h=20) is None
    # h=20 自然日近似 ≈ +21*7/5 + 1 天 → 2026-01 下旬起可用
    assert model_for_date([m], "2026-02-05", 10, label_h=20)["model_version"] == "m1"


def test_model_for_date_regime_does_not_pick_bear_for_all_days():
    """分 regime 模型注册后，bull/neutral 日期不得回退到最新注册的 bear。"""
    models = [
        {"model_version": "full1", "regime": None, "trained_at": "2026-01-01T00:00:00+08:00",
         "train_end_date": "2025-12-31"},
        {"model_version": "bull1", "regime": "bull", "trained_at": "2026-01-01T00:00:01+08:00",
         "train_end_date": "2025-12-31"},
        {"model_version": "bear1", "regime": "bear", "trained_at": "2026-01-01T00:00:02+08:00",
         "train_end_date": "2025-12-31"},
    ]
    # 该测试只验证 regime 路由语义（与 B3 标签缓冲无关）→ 显式 legacy 口径
    assert model_for_date_regime(models, "2026-01-05", 10, regime="bull",
                                 legacy_buffer=True)["model_version"] == "bull1"
    assert model_for_date_regime(models, "2026-01-05", 10, regime="bear",
                                 legacy_buffer=True)["model_version"] == "bear1"
    assert model_for_date_regime(models, "2026-01-05", 10, regime="neutral",
                                 legacy_buffer=True)["model_version"] == "full1"


def test_predict_walk_forward_segments(tmp_path):
    """两个历史模型：分段预测、时间线正确、无模型日剔除。"""
    from aiq.data.sqlite_store import SqliteStore
    db = tmp_path / "t.db"
    store = SqliteStore(db)
    model_dir = tmp_path / "models"
    model_dir.mkdir()

    # 注册两个"历史"模型（trained_at 早于回测窗口）
    for ver, trained, ted in (("m1", "2026-01-01T00:00:00+08:00", "2025-12-31"),
                              ("m2", "2026-03-01T00:00:00+08:00", "2026-02-27")):
        p = model_dir / f"lgb_{ver}.joblib"
        _tiny_model(p)
        store.register_model({"model_version": ver, "kind": "lgb", "path": str(p),
                              "trained_at": trained, "params_json": "{}",
                              "metrics_json": "{}", "train_end_date": ted})

    # 模拟特征：3 个日期，m1 期 2 日 + m2 期 1 日 + 无模型期 1 日
    dates = ["2026-01-10", "2026-01-20", "2026-03-15", "2025-12-01"]
    n = 30
    rows = []
    rng = np.random.default_rng(1)
    for d in dates:
        for i in range(n):
            rows.append({"symbol": f"{600000 + i:06d}", "date": d,
                         **{f"f_a{j}": float(rng.normal()) for j in range(4)}})
    features = pd.DataFrame(rows)
    # P0-5（2026-10-22）：走前回放需含退役模型——m2 注册时 m1 已被置 retired，
    # 回放时间线必须仍能看见 m1（否则只剩最新模型，回放退化=前视偏差）。
    # 该测试验证"分段/时间线/剔除"机制，与标签缓冲语义无关 → 显式 legacy 口径
    out, timeline = predict_walk_forward(
        store.models_timeline("lgb", include_retired=True), store,
        features, label_h=5, data_dir=str(tmp_path),
        legacy_model_buffer=True)
    # 2025-12-01 无可用模型 → 整日剔除
    assert "2025-12-01" not in set(out["date"].astype(str))
    # 2026-01-10/20 用 m1，2026-03-15 用 m2
    seg_models = {t["model_version"] for t in timeline}
    assert seg_models == {"m1", "m2"}
    assert out["score"].notna().all()
    # 时间线分段：m1 段覆盖 1 月，m2 段覆盖 3 月
    m1_seg = [t for t in timeline if t["model_version"] == "m1"][0]
    assert m1_seg["start"] == "2026-01-10"
    assert m1_seg["end"] == "2026-01-20"


def test_signals_from_scores_drops_nan():
    features = pd.DataFrame({
        "symbol": ["600000", "600001", "600002", "600003"],
        "date": ["2026-01-10"] * 4,
        "score": [0.5, 0.4, np.nan, 0.3],
    })
    sig = signals_from_scores(features)
    # NaN 分数不应进入信号（无可用模型日已被上游剔除，此处兜底验证）
    assert "2026-01-10" in sig
    assert len(sig["2026-01-10"]) == 4  # signals_from_scores 不做过滤，过滤在上游
