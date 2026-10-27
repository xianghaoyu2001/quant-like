"""多周期标签集成（2026-10-23，任务 A）。

覆盖三条验收：
  1. 三个 horizon 都训练 + 注册（同一基础版本号的兄弟：`<base>_h5/_h10/_h20`），
     且各自 `metrics.label_h` 正确、整组 active（绕开 register_model 的同桶退役）；
  2. 组合分数确实是**逐日横截面 rank 平均**（复用 lgb_model._weighted_rank_avg），
     而不是"多日样本拍平后整体 rank"；
  3. 组合 `ic_test` 被算出（逐日 spearman 均值，对主周期标签），并给出成员对
     主周期标签的 IC 作为对照。
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from aiq.ml import multi_horizon as mh
from aiq.data.sqlite_store import SqliteStore

DATA_VERSION = "v1"
_DATES = pd.bdate_range("2025-01-02", periods=240).strftime("%Y-%m-%d").tolist()


# --------------------------------------------------------------------------
# 单元：配置解析
# --------------------------------------------------------------------------

def test_horizons_from_config_and_primary():
    assert mh.horizons_from_config(None) == [20]                    # 兜底
    assert mh.horizons_from_config({}) == [20]
    assert mh.horizons_from_config({"ml": {"label_h": 10}}) == [10]
    assert mh.horizons_from_config({"ml": {"horizons": [20, 5, 10]}}) == [5, 10, 20]
    assert mh.horizons_from_config({"ml": {"horizons": [5, 5, 10]}}) == [5, 10]
    # 非法值被丢弃；全非法 → 回退 label_h
    assert mh.horizons_from_config(
        {"ml": {"horizons": [0, -3, "x"], "label_h": 7}}) == [7]

    assert mh.is_multi_horizon({"ml": {"horizons": [20]}}) is False
    assert mh.is_multi_horizon({"ml": {"horizons": [5, 20]}}) is True

    # 主周期 = 持仓周期（label_h）在集合内就用它，否则取最大 h
    assert mh.primary_horizon({"ml": {"horizons": [5, 10, 20], "label_h": 20}}) == 20
    assert mh.primary_horizon({"ml": {"horizons": [5, 10], "label_h": 20}}) == 10
    assert mh.primary_horizon({"ml": {"horizons": [5, 10], "label_h": 10}}) == 10


# --------------------------------------------------------------------------
# 单元：组合 = 逐日横截面 rank 平均
# --------------------------------------------------------------------------

def _member(scores_by_date: dict[str, list[float]], target_by_date: dict[str, list[float]],
            version: str, h: int) -> dict:
    rows, tgts = [], []
    for d, sc in scores_by_date.items():
        syms = [f"S{i:02d}" for i in range(len(sc))]
        rows.append(pd.DataFrame({"date": d, "symbol": syms, "score": sc}))
        tgts.extend(target_by_date[d])
    return {"version": version, "horizon": h,
            "test": pd.concat(rows, ignore_index=True),
            "target": np.asarray(tgts, dtype=float), "metrics": {}}


def test_combo_is_daily_rank_average_not_global():
    """两日期量纲相差 100 倍：逐日 rank 下同序号股票的组合分应完全相同。"""
    from scipy.stats import rankdata

    dates = ["2025-06-02", "2025-06-03"]
    base = list(range(1, 13))                       # 12 只
    h5 = {dates[0]: [float(x) for x in base],
          dates[1]: [float(x) * 100 for x in base]}   # 第二天整体放大 100 倍
    h10 = {dates[0]: [float(13 - x) for x in base],
           dates[1]: [float(13 - x) * 100 for x in base]}
    tgt = {dates[0]: [0.01 * x for x in base], dates[1]: [0.01 * x for x in base]}
    members = {5: _member(h5, tgt, "v_h5", 5), 10: _member(h10, tgt, "v_h10", 10)}

    out = mh.combine_horizon_scores(members, primary_h=10)
    assert out["horizons"] == [5, 10]
    assert out["n_days"] == 2
    assert out["combo_ic_test"] is not None

    # 手工核对第一日：rank/n 后等权平均
    exp = 0.5 * (rankdata(h5[dates[0]]) / 12 + rankdata(h10[dates[0]]) / 12)
    # 由于两日内的排序完全相同，组合分在两日应逐位相等
    frames = {h: mh._member_frame(members[h]) for h in (5, 10)}
    merged = None
    for h in (5, 10):
        f = frames[h].set_index(["date", "symbol"])["score"].rename(f"s{h}")
        merged = f.to_frame() if merged is None else merged.join(f, how="inner")
    from aiq.ml.lgb_model import _weighted_rank_avg
    d0 = merged.loc[dates[0]]
    got0 = _weighted_rank_avg([d0["s5"].to_numpy(), d0["s10"].to_numpy()])
    d1 = merged.loc[dates[1]]
    got1 = _weighted_rank_avg([d1["s5"].to_numpy(), d1["s10"].to_numpy()])
    assert np.allclose(got0, exp)
    assert np.allclose(got0, got1)        # 逐日归一 → 两日同分（全局 rank 会不等）

    # 成员冗余度诊断有输出
    assert out["score_corr"]["5v10"] == pytest.approx(-1.0, abs=1e-9)
    assert set(out["member_ic_vs_primary"]) == {"5", "10"}


def test_combo_handles_no_overlap_and_empty():
    assert mh.combine_horizon_scores({})["combo_ic_test"] is None
    a = {"version": "a", "horizon": 5,
         "test": pd.DataFrame({"date": ["d1"], "symbol": ["X"], "score": [1.0]}),
         "target": np.array([0.01])}
    b = {"version": "b", "horizon": 10,
         "test": pd.DataFrame({"date": ["d2"], "symbol": ["Y"], "score": [1.0]}),
         "target": np.array([0.01])}
    out = mh.combine_horizon_scores({5: a, 10: b})
    assert out["combo_ic_test"] is None and "无重叠" in out["note"]


# --------------------------------------------------------------------------
# 集成：三周期训练 + 注册 + 组合评估
# --------------------------------------------------------------------------

def _sine_bars(n_sym: int = 12) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    rng = np.random.default_rng(23)
    for i in range(n_sym):
        sym = f"6002{i:02d}"
        period = 8 + i
        rets = (0.03 * np.sin(2 * np.pi * np.arange(len(_DATES)) / period + i)
                + rng.normal(0, 0.002, len(_DATES)))
        price = 20 * np.cumprod(1 + rets)
        out[sym] = pd.DataFrame({
            "symbol": sym, "trade_date": _DATES,
            "open": price * 0.999, "high": price * 1.01, "low": price * 0.99,
            "close": price, "volume": rng.uniform(1e6, 5e6, len(_DATES)),
            "amount": None, "limit_up": price * 1.1, "limit_down": price * 0.9,
            "suspended": 0,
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


def _train_store(tmp_path) -> SqliteStore:
    store = SqliteStore(tmp_path / "test.db")
    bars = _sine_bars()
    for df in bars.values():
        store.upsert_bars(df.to_dict("records"), DATA_VERSION)
    for sym in [s for s in bars if s != "000300"]:
        store.execute(
            "INSERT INTO instrument(symbol, name, board, is_st, status) "
            "VALUES(?,?,?,?,?)", (sym, f"股{sym}", sym[:3], 0, "active"))
    return store


def _cfg(tmp_path, horizons) -> dict:
    return {
        "paths": {"data_dir": str(tmp_path), "db_file": "test.db"},
        "ml": {
            "label_h": 10, "label_threshold": 0.03,
            "horizons": list(horizons),
            "train_years": 5, "train_min_bars": 100, "min_bars": 50,
            "history_min_bars": 50, "n_seeds": 1,
            "sample_decay_halflife_days": 0,
            "calibrate_prob": False, "monotone_caps": False,
            "engine": "lightgbm", "use_ranker": False, "cv_folds": 2,
            "ensemble": [], "auto_ensemble_k": 1, "refit_full": True,
            # 关闭质量门：本测试验的是多周期管线，不是信号强弱（合成数据
            # 的 ic_test 可能落在门槛边缘，导致偶发不注册 → 测试不稳定）
            "min_auc": 0.0, "min_ic": -1.0, "min_best_iteration": 1,
            # 2026-10-27 审计 B9：生产新增 min_test_days=60（防小样本偶发高 IC）。
            # 本测试用合成数据、test 段只有 ~16 天 → 必须显式关闭该门，
            # 否则模型被拒注册、combo_ic_test 恒 None（测试验的是多周期管线）。
            "min_test_days": 0,
            "tune": {"enabled": False},
            "lgb_params": {
                "n_estimators": 60, "learning_rate": 0.1, "num_leaves": 15,
                "min_child_samples": 10, "feature_fraction": 0.9,
                "bagging_fraction": 0.9, "bagging_freq": 1,
                "lambda_l1": 0.1, "lambda_l2": 0.1,
                "early_stopping_rounds": 30, "seed": 42,
            },
        },
        "backtest": {"commission_rate": 0.00025, "stamp_tax_rate": 0.0005,
                     "slippage": 0.001},
    }


def test_train_multi_horizon_registers_each_horizon(tmp_path):
    store = _train_store(tmp_path)
    cfg = _cfg(tmp_path, horizons=[3, 5, 10])

    out = mh.train_multi_horizon(cfg)

    # ① 三个周期都注册成功，版本号是同一基础版本的兄弟
    assert sorted(int(k) for k in out["versions"]) == [3, 5, 10]
    versions = list(out["versions"].values())
    assert len(set(versions)) == 3
    bases = {v.rsplit("_h", 1)[0] for v in versions}
    assert len(bases) == 1, versions
    for h, v in out["versions"].items():
        assert v.endswith(f"_h{h}")

    rows = {r["model_version"]: r for r in store.query(
        "SELECT model_version, status, metrics_json, path FROM model_registry")}
    assert set(versions) <= set(rows)
    for h, v in out["versions"].items():
        m = json.loads(rows[v]["metrics_json"])
        # ② 每个周期记录自己的 label_h / horizon
        assert m.get("label_h") == int(h)
        assert m.get("horizon") == int(h)
        assert m.get("horizons") == [3, 5, 10]
        # held-out test 段的诚实指标在场
        assert m.get("ic_test") is not None and int(m.get("test_days") or 0) >= 1
        # ③ register_model 会同桶退役，多周期收口后必须整组 active
        assert rows[v]["status"] == "active", v

    # ④ 组合评估：组合 IC 与成员 IC 都算出来了
    assert out["combo_ic_test"] is not None
    assert out["combo_icir_test"] is not None
    assert out["primary_h"] == 10                       # label_h=10 在集合内
    assert out["n_days"] >= 1 and out["n_rows"] >= 10
    assert set(out["member_ic_vs_primary"]) == {"3", "5", "10"}
    assert out["failed"] == {}
    # 成员打分相关性有诊断值（同源特征+同标签族，通常显著为正）
    assert set(out["score_corr"]) == {"3v5", "3v10", "5v10"}

    # ⑤ 推理侧能列出三条路径，且 predict_ensemble 可用（复用既有实现）
    paths = mh.horizon_model_paths(store, cfg)
    assert len(paths) == 3
    from aiq.ml.lgb_model import predict_ensemble
    feats = pd.DataFrame([{"symbol": "600200", "f_ret_1": 0.01, "f_ret_5": 0.02,
                           "f_volatility_20": 0.01},
                          {"symbol": "600201", "f_ret_1": -0.01, "f_ret_5": 0.0,
                           "f_volatility_20": 0.02}])
    scores = predict_ensemble(paths, feats)
    assert len(scores) == 2


def test_single_horizon_degrades_to_plain_training(tmp_path):
    """horizons 只有一个元素 → 不走集成：无 _h 后缀、单条路径、combo=该模型 ic_test。"""
    store = _train_store(tmp_path)
    cfg = _cfg(tmp_path, horizons=[10])
    out = mh.train_multi_horizon(cfg)
    v = out["versions"]["10"]
    assert "_h10" not in v                        # 单周期不加后缀
    assert mh.horizon_model_paths(store, cfg) == []   # 未启用多周期 → []
    assert out["combo_ic_test"] is not None       # 与单模型的 ic_test 同值
    assert "单周期" in out["note"]


def test_horizon_model_paths_requires_all_members(tmp_path):
    """成员不齐时返回 []（调用方回退单模型），不做半吊子集成。"""
    store = _train_store(tmp_path)
    cfg = _cfg(tmp_path, horizons=[5, 10])
    for i, h in enumerate([5]):                   # 只注册 h=5
        store.register_model({
            "model_version": f"lgb_x_h{h}", "kind": "lgb", "path": "",
            "trained_at": f"2026-10-2{i + 1}T00:00:00",
            "params_json": "{}",
            "metrics_json": json.dumps({"label_h": h, "ic_test": 0.05}),
            "train_end_date": "2026-10-20", "regime": None, "profile": None,
        })
    assert mh.latest_horizon_models(store, cfg) != {}
    assert mh.horizon_model_paths(store, cfg) == []      # h=10 缺失 → []


def test_latest_horizon_models_picks_newest_per_horizon(tmp_path):
    store = SqliteStore(tmp_path / "test.db")
    cfg = _cfg(tmp_path, horizons=[5, 10])

    def _reg(ver, h, trained_at, path=""):
        store.register_model({
            "model_version": ver, "kind": "lgb", "path": path,
            "trained_at": trained_at, "params_json": "{}",
            "metrics_json": json.dumps({"label_h": h}), "train_end_date": "2026-10-20",
            "regime": None, "profile": None,
        })

    _reg("lgb_a_h5", 5, "2026-10-01T00:00:00")
    _reg("lgb_a_h10", 10, "2026-10-01T00:00:01")
    # 坑的现场：register_model 按 (kind, regime, profile) 退役同桶旧模型，
    # 多周期的 h5/h10 恰好在同一桶 → 只训完 h10 时 h5 已被退役。
    assert set(mh.latest_horizon_models(store, cfg)) == {10}
    # train_multi_horizon 收口时会复原整组（同一次产出的相干模型组）
    mh._revive_horizon_versions(cfg, ["lgb_a_h5", "lgb_a_h10"])
    got = mh.latest_horizon_models(store, cfg)
    assert set(got) == {5, 10}

    # 新一代只重训了 h5：h5 取最新，h10 仍是上一代（同样需要复原）
    _reg("lgb_b_h5", 5, "2026-10-02T00:00:00")
    mh._revive_horizon_versions(cfg, ["lgb_b_h5", "lgb_a_h10"])
    got = mh.latest_horizon_models(store, cfg)
    assert got[5]["model_version"] == "lgb_b_h5"
    assert got[10]["model_version"] == "lgb_a_h10"

    # 只返回配置内的周期（配置 [5,10] 不会把 20 带进来）
    _reg("lgb_c_h20", 20, "2026-10-03T00:00:00")
    mh._revive_horizon_versions(cfg, ["lgb_b_h5", "lgb_a_h10", "lgb_c_h20"])
    assert set(mh.latest_horizon_models(store, cfg)) == {5, 10}


def test_horizon_of_model_fallbacks():
    cfg_multi = {"ml": {"horizons": [5, 10], "label_h": 10}}
    cfg_single = {"ml": {"horizons": [20], "label_h": 20}}
    # ① metrics 权威
    assert mh.horizon_of_model(
        {"model_version": "lgb_x_h5", "metrics_json": json.dumps({"label_h": 10})},
        cfg_multi) == 10
    # ② 版本号后缀
    assert mh.horizon_of_model(
        {"model_version": "lgb_x_h7", "metrics_json": "{}"}, cfg_multi) == 7
    # ③ 都没有 + 单周期配置 → 归到该周期；多周期配置 → 无法判定
    assert mh.horizon_of_model({"model_version": "lgb_x", "metrics_json": "{}"},
                               cfg_single) == 20
    assert mh.horizon_of_model({"model_version": "lgb_x", "metrics_json": "{}"},
                               cfg_multi) is None
    # 脏 metrics 不应抛异常
    assert mh.horizon_of_model({"model_version": "lgb_x",
                                "metrics_json": "not-json"}, cfg_single) == 20
