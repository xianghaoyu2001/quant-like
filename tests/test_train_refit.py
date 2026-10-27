"""M1 回归（2026-08-16）：训练管线全量回灌重训（refit_full）。

旧行为缺陷：最终注册模型 = 80% 窗口的选择模型（train_end 落后部署日一整年，
最近 20% 数据只用于早停选树数、从未参与训练）。修复后：选择模型确定
best_iteration → 固定树数在 train+valid 全窗口重训 → 注册回灌模型；
metrics 沿用选择模型的验证集口径（诚实 OOS）并标记 refit=true。

P0-2/P0-5/P0-6/P1-1（2026-10-22）新增覆盖：
- 三段切分 train/valid/test：注册 metrics 里有 held-out 的 ic_test/icir_test/
  test_days，且回灌训练只含 train+valid（train_end_date < 最后交易日 = test 不可见）；
- 模型注册记录标签定义（target_col/label_h/label_industry_neutral/fit_labels/
  median_group）与分轨 profile；注册新模型会把同轨道旧模型置 retired；
- 质量门 min_auc / min_best_iteration 接上真实消费（不再是死配置）；
- 分轨训练 run_training(profile=..., boards=...) 与 model_version 后缀；
- load_valuation_many 新增 start/end 时间窗口（向后兼容）。
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from aiq.data.sqlite_store import SqliteStore

DATA_VERSION = "v1"

_DATES = pd.bdate_range("2025-01-02", periods=260).strftime("%Y-%m-%d").tolist()


def _sine_bars() -> dict[str, pd.DataFrame]:
    """16 只 × 260 日：正弦收益路径（相位分散）——近期收益特征可预测前向收益。"""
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
    # 指数（市场状态特征输入）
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
def train_store(tmp_path) -> SqliteStore:
    store = SqliteStore(tmp_path / "test.db")
    bars = _sine_bars()
    for df in bars.values():
        store.upsert_bars(df.to_dict("records"), DATA_VERSION)
    for sym in [s for s in bars if s != "000300"]:
        store.execute(
            "INSERT INTO instrument(symbol, name, board, is_st, status) "
            "VALUES(?,?,?,?,?)", (sym, f"股{sym}", sym[:3], 0, "active"))
    return store


def _cfg(tmp_path) -> dict:
    return {
        "paths": {"data_dir": str(tmp_path), "db_file": "test.db"},
        "ml": {
            "label_h": 5, "label_threshold": 0.03,
            "train_years": 5, "train_min_bars": 100, "min_bars": 50,
            "history_min_bars": 50, "n_seeds": 1,
            "sample_decay_halflife_days": 0,
            "calibrate_prob": False, "monotone_caps": False,
            "engine": "lightgbm", "use_ranker": False, "cv_folds": 2,
            "ensemble": [], "auto_ensemble_k": 1,
            "refit_full": True,
            # P1-1：质量门真实消费（此前是死配置）
            # B9（2026-10-27 t2 审计）：schema 默认升到 min_ic=0.05 /
            # min_test_days=60；合成数据的 test 窗只有 ~39 天、IC 符号不稳定，
            # 所以本 fixture 显式关闭这两道门（门本身的行为由
            # test_quality_gate_* 与 tests/test_audit_model_label_fixes.py 覆盖）。
            "min_auc": 0.50, "min_best_iteration": 1,
            "min_ic": -1.0, "min_test_days": 0,
            "tune": {"enabled": False},
            "lgb_params": {
                "n_estimators": 200, "learning_rate": 0.1, "num_leaves": 15,
                "min_child_samples": 10, "feature_fraction": 0.9,
                "bagging_fraction": 0.9, "bagging_freq": 1,
                "lambda_l1": 0.1, "lambda_l2": 0.1,
                "early_stopping_rounds": 50, "seed": 42,
            },
        },
        "backtest": {
            "commission_rate": 0.00025, "stamp_tax_rate": 0.0005,
            "slippage": 0.001,
        },
    }


def test_run_training_refits_on_full_window(train_store, tmp_path):
    from aiq.pipeline.train import run_training
    ver = run_training(_cfg(tmp_path))
    assert ver not in ("skipped_degenerate", None)
    assert not ver.startswith("skipped")

    row = train_store.query_one(
        "SELECT * FROM model_registry WHERE model_version=?", (ver,))
    assert row is not None and row["regime"] is None
    # P0-3：ml.regime_models 默认 false → 只注册全量单模型（不再有三件套）
    all_rows = train_store.query("SELECT model_version, regime FROM model_registry")
    assert len(all_rows) == 1 and all_rows[0]["model_version"] == ver
    # P0-5：默认轨道 profile=None + 新注册模型 active
    assert row["profile"] is None
    assert row["status"] in (None, "active")
    m = json.loads(row["metrics_json"])
    assert m.get("refit") is True
    assert int(m.get("refit_n_estimators") or 0) >= 1
    # P0-2：回灌训练只含 train+valid——最后一段（test）不参与训练
    assert m.get("refit_excludes_test") is True
    assert row["train_end_date"] < _DATES[-1]

    # P0-2：诚实样本外指标（held-out test 段只报一次）
    assert m.get("eval_protocol") == "terminal_holdout"
    assert m.get("ic_test") is not None
    assert m.get("icir_test") is not None
    assert int(m.get("test_days") or 0) >= 1
    # 选择集指标仍在（口径不同：被早停选择过 → 乐观值）
    assert m.get("ic_valid") is not None and m.get("ic_days") is not None
    cv = m.get("cv") or {}
    assert cv.get("eval_protocol") == "nested_cv"
    assert cv.get("ic_mean") is not None          # 乐观值（保留与历史可比）
    assert cv.get("ic_test_mean") is not None      # 诚实样本外
    assert "选择后乐观值" in str(cv.get("note") or "")

    # P0-5：标签定义写进注册 metrics（08-26 口径切换可追溯）
    assert m.get("target_col") == "ret_fwd_excess"
    assert m.get("label_h") == 5
    assert m.get("label_industry_neutral") is False
    assert m.get("fit_labels") == "continuous"
    assert "median_group" in m and m["median_group"] is None
    # P1-2：AUC 的 y 换成与训练目标同源的 y_buy_q
    assert m.get("auc_label_col") == "y_buy_q"
    assert m.get("auc_y_buy") is not None

    # 回灌模型 train_end 落在验证段（80% 边界之后），不再是滞后一年的选择模型
    dates = _DATES
    cut = int(len(dates) * 0.8)
    assert row["train_end_date"] >= dates[cut]

    # 回灌模型文件与选择模型文件都存在
    models_dir = tmp_path / "models"
    assert (models_dir / f"lgb_{ver}.joblib").exists()
    assert (models_dir / f"lgb_{ver}_sel.joblib").exists()

    # 回灌模型可用（predict 不炸）
    from aiq.ml.lgb_model import predict
    feats = pd.DataFrame([{"symbol": "600100", "f_ret_1": 0.01, "f_ret_5": 0.02,
                           "f_volatility_20": 0.01}])
    scores = predict(str(models_dir / f"lgb_{ver}.joblib"), feats)
    assert len(scores) == 1


def test_train_fixed_trees_without_early_stop(tmp_path):
    """回灌调用的训练形态：固定 n_estimators、无早停——不炸且树数生效。"""
    from aiq.ml.lgb_model import train
    rng = np.random.default_rng(5)
    rows = []
    for d in pd.bdate_range("2024-01-02", periods=30).strftime("%Y-%m-%d"):
        for i in range(30):
            x = rng.normal(0, 1)
            rows.append({"date": d, "symbol": f"S{i}", "f_ret_1": x,
                         "ret_fwd_excess": x + rng.normal(0, 0.1), "y_buy": 0.0})
    df = pd.DataFrame(rows)
    params = {"n_estimators": 7, "learning_rate": 0.1, "num_leaves": 4,
              "min_child_samples": 5, "seed": 42, "early_stopping_rounds": None}
    art = train(df, df, params, "refit_probe", tmp_path, use_ranker=False)
    import joblib
    payload = joblib.load(tmp_path / "lgb_refit_probe.joblib")
    assert payload["model"].n_estimators == 7
    # 无早停时 best_iteration_ 为 0/None（非正数）——不影响回灌逻辑
    assert not art.metrics.get("best_iteration")


# ---------------- P1-1：质量门接上真实消费 ----------------

def test_quality_gate_min_auc_and_min_best_iteration():
    """质量门：AUC 只看**同源**的 auc_fit；缺失时不回退 auc_y_buy（2026-10-23 修复）。

    历史坑：auc_y_buy 是"绝对收益截面 top20% 的 AUC"，对行业中性/秩目标恒≈0.5，
    与模型好坏无关。旧实现缺失 auc_fit 时回退到它 → 任何回归标签的健康模型
    都会被误拒（实测 star/rank_cont：valid rank_ic 0.11~0.13，却被 auc=0.4595 拒）。
    """
    from aiq.pipeline.train import _quality_gate

    cfg = {"ml": {"min_auc": 0.50, "min_best_iteration": 2}}
    # 有 auc_fit 时正常判定
    assert _quality_gate({"auc_fit": 0.55, "best_iteration": 5}, cfg) is None
    low_auc = _quality_gate({"auc_fit": 0.45, "best_iteration": 5}, cfg)
    assert low_auc and "min_auc" in low_auc
    # 只有 auc_y_buy、没有 auc_fit → **拒绝上线**（2026-10-26 审计 P1-8 变更）。
    #
    # 旧断言是 `is None`（放行），理由"AUC 只看同源 auc_fit，缺失时不用异构指标
    # 判负"。但审计指出：这等于 fail-open —— 一个**没有任何有效质量指标**的模型
    # 也能通过门进入生产。`auc_y_buy` 与训练目标不同源，本来就不能当正据；
    # 既然没有同源指标可判，正确做法是**不部署**，而不是当成通过。
    # （保留的旧路径：IC 缺失但 auc_fit 存在 → 仍放行，见上一个断言。）
    _only_hetero = _quality_gate({"auc_y_buy": 0.45, "best_iteration": 5}, cfg)
    assert _only_hetero and "auc_fit" in _only_hetero
    # 同上：只有异构指标 auc_y_buy、无任何同源指标 → 拒绝（不再放行）
    assert _quality_gate({"auc_y_buy": 0.49}, {}) is not None
    # 树数门仍然生效
    low_it = _quality_gate({"auc_fit": 0.55, "best_iteration": 1}, cfg)
    assert low_it and "min_best_iteration" in low_it
    # 指标全部不可得（含 auc_fit=None）→ 拒绝（审计 P1-8 fail-closed）。
    # 旧语义"指标不可得不拦"正是被审计点名的"空指标放行"。
    assert _quality_gate({"auc_fit": None, "best_iteration": 5}, cfg) is not None
    assert _quality_gate({"auc_fit": 0.55}, cfg) is None
    # cfg 未配置时取 schema 默认：min_auc=0.50
    assert _quality_gate({"auc_fit": 0.49}, {}) is not None
    assert _quality_gate({"auc_fit": 0.51}, {}) is None


# ---------------- P0-5：分轨注册 / 退役 / profile 过滤 ----------------

def _reg(store: SqliteStore, version: str, trained_at: str = "2025-01-01T00:00:00",
         **kw) -> None:
    store.register_model({
        "model_version": version, "kind": "lgb", "path": "",
        "trained_at": trained_at, "params_json": "{}", "metrics_json": "{}",
        "train_end_date": "2025-01-01", **kw,
    })


def _status(store: SqliteStore, version: str) -> str | None:
    row = store.query_one(
        "SELECT status FROM model_registry WHERE model_version=?", (version,))
    return row["status"] if row else None


def test_register_model_retires_same_track_and_profile_filters(store):
    _reg(store, "full_v1", regime=None, profile=None)
    _reg(store, "star_v1", regime=None, profile="star")
    # 不同轨道（profile）互不退役
    assert _status(store, "full_v1") in (None, "active")
    assert _status(store, "star_v1") in (None, "active")

    # 同 kind+regime+profile 再注册 → 旧模型 retired（旧实现从不置 retired）
    _reg(store, "full_v2", trained_at="2025-02-01T00:00:00", regime=None, profile=None)
    assert _status(store, "full_v1") == "retired"
    assert _status(store, "star_v1") in (None, "active")

    # latest_model：不传 profile = 旧调用兼容（跨轨道取最新全量模型）
    assert store.latest_model("lgb")["model_version"] == "full_v2"
    assert store.latest_model("lgb", profile="star")["model_version"] == "star_v1"
    assert store.latest_model("lgb", profile="unknown") is None
    # models_timeline 默认过滤 retired；回放场景可显式 include_retired=True
    assert [r["model_version"] for r in store.models_timeline("lgb")] == \
        ["star_v1", "full_v2"]
    assert [r["model_version"] for r in
            store.models_timeline("lgb", include_retired=True)] == \
        ["full_v1", "star_v1", "full_v2"]

    # regime 桶独立退役：bull 桶的注册不影响全量轨道
    _reg(store, "bull_v1", trained_at="2025-03-01T00:00:00", regime="bull", profile=None)
    _reg(store, "bear_v1", trained_at="2025-03-02T00:00:00", regime="bear", profile=None)
    assert store.latest_model("lgb", regime="bull")["model_version"] == "bull_v1"
    _reg(store, "bull_v2", trained_at="2025-04-01T00:00:00", regime="bull", profile=None)
    assert _status(store, "bull_v1") == "retired"
    assert store.latest_model("lgb", regime="bull")["model_version"] == "bull_v2"
    assert _status(store, "full_v2") in (None, "active")


def test_gen_model_version_profile_suffix():
    from aiq.ml import registry
    v0 = registry.gen_model_version()
    assert v0.startswith("lgb_") and not v0.endswith("_star")
    v1 = registry.gen_model_version("star")
    assert v1.startswith("lgb_") and v1.endswith("_star")


def test_run_training_profile_track(train_store, tmp_path):
    """P0-6：profile 只做注册标记（列 + 版本后缀），不 import aiq.profiles。"""
    from aiq.pipeline.train import run_training
    ver = run_training(_cfg(tmp_path), profile="star", boards=["600"])
    assert ver.endswith("_star") and ver.startswith("lgb_")
    row = train_store.query_one(
        "SELECT * FROM model_registry WHERE model_version=?", (ver,))
    assert row is not None
    assert row["profile"] == "star"
    assert train_store.latest_model("lgb", profile="star")["model_version"] == ver
    # boards 与实际股票池不匹配 → 明确报错（不静默训全市场）
    with pytest.raises(RuntimeError, match="boards"):
        run_training(_cfg(tmp_path), boards=["688"])


# ---------------- 分轨训练：并集算特征 + 全市场 population（审计 B P0-2） ----------------

def _mixed_bars() -> dict[str, pd.DataFrame]:
    """4 只科创板（688）+ 4 只沪主板（600）× 260 日，正弦路径。"""
    out: dict[str, pd.DataFrame] = {}
    rng = np.random.default_rng(17)
    for i, sym in enumerate(["688001", "688002", "688003", "688004",
                             "600519", "600520", "600521", "600522"]):
        period = 9 + i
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


def test_boards_training_uses_union_features_and_full_market_population(tmp_path,
                                                                       monkeypatch):
    """分轨训练：特征在**并集**上算（缓存键只有 data_version，不能按轨各算一份），
    行业/市场状态 builder 吃全市场 population，训前才按轨过滤样本。"""
    from aiq.ml import lgb_model as lm
    from aiq.ml.lgb_model import ModelArtifact
    import aiq.features.pipeline as fp
    import aiq.pipeline.train as T

    # 必须与 _cfg() 的 paths.db_file 一致（"test.db"）：run_training 内部会按
    # cfg 自己打开 DB，用别的文件名会让它读到空库 → "库内无日线数据"。
    store = SqliteStore(tmp_path / "test.db")
    bars = _mixed_bars()
    for df in bars.values():
        store.upsert_bars(df.to_dict("records"), DATA_VERSION)
    all_syms = {s for s in bars if s != "000300"}
    for sym in all_syms:
        store.execute(
            "INSERT INTO instrument(symbol, name, board, is_st, status) "
            "VALUES(?,?,?,?,?)", (sym, f"股{sym}", sym[:3], 0, "active"))

    captured: dict = {}
    real_mom, real_state, real_mkt = (fp.build_industry_momentum,
                                      fp.build_industry_state, fp.build_market_state)
    real_labels = T.make_labels

    def _mom(bars_arg, industry_map=None, **kw):
        captured.setdefault("mom", set(bars_arg))
        return {}

    def _state(bars_arg, industry_map=None, *a, **kw):
        captured.setdefault("state", set(bars_arg))
        return {}

    def _mkt(index_bars=None, bars_by_symbol=None, **kw):
        captured.setdefault("mkt", set(bars_by_symbol or {}))
        return {}

    def _labels(features, bars_arg, *a, **kw):
        captured.setdefault("label_syms", set(features["symbol"].astype(str)))
        return real_labels(features, bars_arg, *a, **kw)

    def _fake_train(tr, va, params, model_version, model_dir, **kw):
        captured.setdefault("train_syms", set(tr["symbol"].astype(str)))
        return ModelArtifact(model_version=model_version, path="", metrics={
            "ic_valid": 0.10, "icir_valid": 1.0, "ic_days": 10,
            "degenerate": False, "best_iteration": 5,
            "auc_y_buy": None, "train_end_date": "2025-01-01",
        })

    monkeypatch.setattr(fp, "build_industry_momentum", _mom)
    monkeypatch.setattr(fp, "build_industry_state", _state)
    monkeypatch.setattr(fp, "build_market_state", _mkt)
    monkeypatch.setattr(T, "make_labels", _labels)
    monkeypatch.setattr(lm, "train", _fake_train)

    cfg = _cfg(tmp_path)
    ver = T.run_training(cfg, profile="star", boards=["688"])
    assert ver.endswith("_star")

    star = {s for s in all_syms if s.startswith("688")}
    # ① 三处 builder 的 population = 全市场并集（含非本轨 600*），不是本轨
    assert captured["mom"] == all_syms, captured.get("mom")
    assert captured["state"] == all_syms
    assert captured["mkt"] == all_syms
    # ② 标签/训练样本只含本轨
    assert captured["label_syms"] == star
    assert captured["train_syms"] <= star and captured["train_syms"]
    # ③ 注册到本轨（profile 列 + 版本后缀）
    row = store.query_one("SELECT * FROM model_registry WHERE model_version=?", (ver,))
    assert row is not None and row["profile"] == "star"


def test_label_min_group_reader():
    """ml.label_min_group 接线（profile 可覆盖：star=10 / main=5，默认 5）。"""
    from aiq.pipeline.train import _label_min_group
    assert _label_min_group({}) == 5
    assert _label_min_group({"ml": {}}) == 5
    assert _label_min_group({"ml": {"label_min_group": 10}}) == 10
    assert _label_min_group({"ml": {"label_min_group": 0}}) == 5      # 非法值回退
    assert _label_min_group({"ml": {"median_group_min_size": 7}}) == 7  # 旧键兼容


# ---------------- 估值批量读取的时间窗口（E 报告 OOM 修复配套） ----------------

def test_load_valuation_many_time_window(store):
    rows = [{"symbol": s, "trade_date": d, "pe_ttm": 10.0, "pb_mrq": 1.0}
            for s in ("600001", "600002")
            for d in ("2025-01-02", "2025-01-03", "2025-01-06")]
    store.upsert_valuation(rows, DATA_VERSION)

    full = store.load_valuation_many(["600001", "600002"], DATA_VERSION)
    assert sum(len(v) for v in full.values()) == 6          # 旧行为：无窗口全量

    win = store.load_valuation_many(["600001", "600002"], DATA_VERSION,
                                    start="2025-01-03", end="2025-01-06")
    assert {r["trade_date"] for r in win["600001"]} == {"2025-01-03", "2025-01-06"}
    assert {r["trade_date"] for r in win["600002"]} == {"2025-01-03", "2025-01-06"}

    only_start = store.load_valuation_many(["600001"], DATA_VERSION, start="2025-01-06")
    assert len(only_start["600001"]) == 1
    only_end = store.load_valuation_many(["600001"], DATA_VERSION, end="2025-01-02")
    assert len(only_end["600001"]) == 1
    assert store.load_valuation_many([], DATA_VERSION) == {}


def test_label_transform_rank_pct_runs_end_to_end(train_store, tmp_path):
    """rank_pct + 连续回归必须能真正跑通 run_training（2026-10-23 矩阵的前置校验）。

    这条测试的目的不是精度，而是**在上服务器烧几小时之前**证明这条新路径不炸：
    标签变换发生在 make_labels 之后、切分之前，任何列名/类型错误都会在这里暴露。
    """
    import json

    from aiq.pipeline.train import run_training

    cfg = _cfg(tmp_path)
    cfg["ml"]["label_transform"] = "rank_pct"
    cfg["ml"]["fit_labels"] = "continuous"
    cfg["ml"]["label_industry_neutral"] = False
    # 合成正弦数据的 IC 符号不稳定 → 关掉 IC 门，只验证"能跑通且落库正确"
    cfg["ml"]["min_ic"] = -1.0

    ver = run_training(cfg)
    assert ver, "rank_pct 路径未能产出模型"

    row = train_store.query_one(
        "SELECT metrics_json FROM model_registry WHERE model_version=?", (ver,))
    m = json.loads(row["metrics_json"])
    assert m["label_transform"] == "rank_pct"
    assert m["label_transform_source_col"] == "ret_fwd_excess"
    assert m["fit_labels"] == "continuous"
    # 逐日 IC 序列必须落库（server_report 的配对检验依赖它）
    assert isinstance(m.get("ic_test_series"), list)


def test_label_transform_raw_is_default(train_store, tmp_path):
    """默认 raw：不配置 label_transform 时行为与改造前一致（落库为 raw）。"""
    import json

    from aiq.pipeline.train import run_training

    cfg = _cfg(tmp_path)
    cfg["ml"]["min_ic"] = -1.0
    ver = run_training(cfg)
    assert ver
    row = train_store.query_one(
        "SELECT metrics_json FROM model_registry WHERE model_version=?", (ver,))
    m = json.loads(row["metrics_json"])
    assert m["label_transform"] == "raw"


def test_deploy_refit_all_produces_two_artifacts(train_store, tmp_path):
    """deploy_refit_all=True：一次训练产两个产物，各司其职（2026-10-23）。

    锁住三条性质：
    ① 评估产物 `<ver>_eval` 的 refit 排除 test（自有 ic_test 是诚实 OOS）；
    ② 部署产物 `<ver>` 的训练含 test → train_end 严格晚于评估产物；
    ③ 部署产物的 metrics 继承评估产物的诚实指标，并标注
       metrics_source=selection_model_terminal_holdout、eval_model_version。
    这是"模型 A/B 有意义"的前提：只要部署模型训练含评估窗，就不能拿它当对照物。
    """
    import json

    from aiq.pipeline.train import run_training

    cfg = _cfg(tmp_path)
    cfg["ml"]["deploy_refit_all"] = True
    cfg["ml"]["min_ic"] = -1.0

    ver = run_training(cfg)
    assert ver

    rows = train_store.query(
        "SELECT model_version, train_end_date, metrics_json, path "
        "FROM model_registry WHERE profile IS NULL")
    vers = {r["model_version"] for r in rows}
    assert ver in vers, f"部署产物缺失: {vers}"
    assert f"{ver}_eval" in vers, f"评估产物缺失: {vers}"

    dep = next(r for r in rows if r["model_version"] == ver)
    ev = next(r for r in rows if r["model_version"] == f"{ver}_eval")
    md = json.loads(dep["metrics_json"])
    me = json.loads(ev["metrics_json"])

    assert me.get("refit_excludes_test") is True
    assert md.get("refit_includes_test") is True
    assert str(dep["train_end_date"]) > str(ev["train_end_date"]), (
        f"部署产物 train_end={dep['train_end_date']} 应晚于评估产物 "
        f"{ev['train_end_date']}")
    assert md.get("metrics_source") == "selection_model_terminal_holdout"
    assert md.get("eval_model_version") == f"{ver}_eval"

    # 2026-10-26 加强（Codex 模型评估 P0-4）：**两个产物必须是独立文件**。
    # 旧实现两个产物共用 lgb_{version}.joblib，部署重训会覆盖评估文件，
    # 两条注册记录 path 完全相同（审计在测试库直接观测到 train_end 不同但
    # path 相同）。只检查元数据的测试发现不了这个缺陷。
    import hashlib
    from pathlib import Path as _P

    _dp = str(dep["path"])
    _ep = str(ev["path"])
    assert _dp != _ep, f"评估/部署产物路径相同（会互相覆盖）: {_dp}"
    assert _P(_ep).exists(), f"评估产物文件不存在: {_ep}"
    assert _P(_dp).exists(), f"部署产物文件不存在: {_dp}"
    _h = lambda _p: hashlib.sha256(_P(_p).read_bytes()).hexdigest()  # noqa: E731
    assert _h(_ep) != _h(_dp), "评估与部署产物文件内容相同（未真正分离）"
    # 部署产物的诚实指标必须与评估产物一致（是从它继承的，不是自己算的）
    assert md.get("ic_test") == me.get("ic_test")


def test_deploy_refit_all_off_by_default_single_artifact(train_store, tmp_path):
    """默认关闭：只注册一个产物（不能悄悄多注册）。"""
    from aiq.pipeline.train import run_training

    cfg = _cfg(tmp_path)
    cfg["ml"]["min_ic"] = -1.0
    ver = run_training(cfg)
    assert ver
    rows = train_store.query(
        "SELECT model_version FROM model_registry WHERE profile IS NULL")
    vers = {r["model_version"] for r in rows}
    assert ver in vers
    assert not any(v.endswith("_eval") for v in vers), f"默认不应产评估产物: {vers}"


# ---------------- 2026-10-27 t2 审计 R12 / R13：标注分支的口径缺陷 ----------------

def test_train_on_all_does_not_emit_fake_oos(train_store, tmp_path):
    """R12（2026-10-27 t2 审计）：train_on_all=true 时 test 已并入回灌训练。

    旧缺陷：`_train_register` 在回灌后仍对 tst 算 `_cross_label_ic`，把**样本内**
    成绩写进 `ic_test_refit` 并标 `ic_test_is_for_deployed_file=True`——两个字段
    语义都是"部署文件的独立 OOS"，会让人/脚本把过拟合当能力。修复后必须：
      trained_on_test=True、deploy_has_independent_oos=False、
      ic_test_is_for_deployed_file=False、不写 ic_test_refit、写跳过原因。
    """
    import json

    from aiq.pipeline.train import run_training

    cfg = _cfg(tmp_path)
    cfg["ml"]["train_on_all"] = True
    cfg["ml"]["min_ic"] = -1.0

    ver = run_training(cfg)
    assert ver and not str(ver).startswith("skipped"), f"训练未产出模型: {ver}"
    row = train_store.query_one(
        "SELECT metrics_json FROM model_registry WHERE model_version=?", (ver,))
    m = json.loads(row["metrics_json"])

    assert m.get("trained_on_test") is True
    assert m.get("deploy_has_independent_oos") is False
    # R12 连带：refit_excludes_test 不能恒为 True（消费方按它判断是否见过 test）
    assert m.get("refit_excludes_test") is False
    assert m.get("ic_test_is_for_deployed_file") is False, (
        "train_on_all 下 test 已进训练，不能标成部署文件的独立 OOS")
    assert m.get("ic_test_refit") is None, (
        f"train_on_all 下不得写样本内 ic_test_refit: {m.get('ic_test_refit')}")
    assert m.get("ic_test_refit_skipped"), "必须写明跳过原因（可审计）"


def test_deploy_refit_all_forces_calibration_off_and_records_columns(
        train_store, tmp_path):
    """R13（2026-10-27 t2 审计）：deploy_refit_all 的两个启用前必修项。

    ① 部署重训的 valid_df=va 已在 `_all_df=tr+va+tst` 内 → 若 `calibrate_prob=true`，
       isotonic 会在**训练内**数据上拟合（样本内校准）并随部署 artifact 保存。
       修复：部署重训强制 calibrate=False（部署 artifact 的 calibrator 必须为 None）。
    ② 部署帧比评估帧大（含 test）→ `dropna_cols` 的列集可能不同，
       "注册指标（评估产物）"与"部署文件输入"可能不是同一特征空间。
       修复：记录 deployed_n_features / eval_n_features /
       deployed_columns_match_eval（不一致时 ERROR，不静默）。
    """
    import json

    import joblib

    from aiq.pipeline.train import run_training

    cfg = _cfg(tmp_path)
    cfg["ml"]["deploy_refit_all"] = True
    cfg["ml"]["calibrate_prob"] = True     # 故意打开：部署侧必须被强制关闭
    cfg["ml"]["min_ic"] = -1.0

    ver = run_training(cfg)
    assert ver and not str(ver).startswith("skipped"), f"训练未产出模型: {ver}"
    row = train_store.query_one(
        "SELECT path, metrics_json FROM model_registry WHERE model_version=?", (ver,))
    md = json.loads(row["metrics_json"])

    # ② 列集口径字段
    assert int(md.get("deployed_n_features") or 0) > 0
    assert int(md.get("eval_n_features") or 0) > 0
    assert md.get("deployed_columns_match_eval") is True, (
        "合成数据下评估/部署列集应一致；不一致时该字段必须为 False 且打 ERROR")
    # ① 部署 artifact 的校准器必须为空（calibrate 被强制 False）
    art = joblib.load(row["path"])
    assert art.get("calibrator") is None, (
        "deploy_refit_all 的 va 在训练集内，部署产物不得带 isotonic 校准器")
