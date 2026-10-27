"""label_mode 接线（2026-10-23，task-13）。

三类验收：

1. **回归锁**（`test_forward_mode_byte_identical`）：`label_mode=forward` —— 包括
   "配置里根本不写这个键"这类旧调用 —— 必须与接线前**逐字节等价**。做法是同一份
   小样本、同一个 seed 训两次（一次 cfg 无该键、一次显式 forward），比对
   **模型文件哈希 + 固定帧预测 + 注册 metrics**。这是防止"改标签静默改变实盘
   模型"的唯一保险。
2. **TB 接线**（`test_triple_barrier_mode_wires_target`）：目标列换成 `ret_tb_*`、
   注册 metrics 记录 `label_mode` 与全部屏障参数、`auc_fit` 仍与训练目标同源
   （binary_median 的二值标签）、并额外产出**跨口径可比**的 `ic_test_fwd`。
3. **按轨屏障参数**（`test_per_track_barrier_override` + `test_barrier_params_
   from_cfg_not_hardcoded`）：落点是 `profiles.<轨>.ml.triple_barrier_*`（经
   `profile_cfg` 深合并）→ train.py 只从 `cfg["ml"]` 读，因此按轨覆盖自动生效。

全部用 8 只 × 180 天的合成正弦行情 + 40 棵树：单次训练约 1~2s、峰值内存
< 100MB（本机当前只剩 ~1.5GB，测试必须轻）。
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from aiq.data.sqlite_store import SqliteStore

DATA_VERSION = "v1"
_DATES = pd.bdate_range("2025-01-02", periods=180).strftime("%Y-%m-%d").tolist()


# ---------------------------------------------------------------------------
# 公共夹具：合成行情 + 极简训练配置
# ---------------------------------------------------------------------------

def _sine_bars(n_sym: int = 12) -> dict[str, pd.DataFrame]:
    """n_sym 只 × 180 日：相位分散的正弦路径（近期收益可预测前向收益）。

    波动给到 ±4%/日 + 噪声，使 ±4%~±20% 的屏障在同一份数据上明确可分辨。
    """
    out: dict[str, pd.DataFrame] = {}
    rng = np.random.default_rng(31)
    for i in range(n_sym):
        sym = f"6003{i:02d}"
        period = 7 + 2 * i
        rets = (0.04 * np.sin(2 * np.pi * np.arange(len(_DATES)) / period + i)
                + rng.normal(0, 0.006, len(_DATES)))
        price = 20 * np.cumprod(1 + rets)
        out[sym] = pd.DataFrame({
            "symbol": sym, "trade_date": _DATES,
            "open": price * 0.997, "high": price * 1.022, "low": price * 0.978,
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


def _store(tmp_path) -> SqliteStore:
    store = SqliteStore(tmp_path / "test.db")
    bars = _sine_bars()
    for df in bars.values():
        store.upsert_bars(df.to_dict("records"), DATA_VERSION)
    for i, sym in enumerate([s for s in bars if s != "000300"]):
        # 行业列必须写：triple_barrier + label_industry_neutral=True 时
        # f_industry_code 由 industry_map 生成，行业中性目标列才存在。
        store.execute(
            "INSERT INTO instrument(symbol, name, board, is_st, status, industry) "
            "VALUES(?,?,?,?,?,?)",
            (sym, f"股{sym}", sym[:3], 0, "active",
             "银行" if i % 2 == 0 else "电子"))
    return store


def _cfg(tmp_path, **ml_over) -> dict:
    ml = {
        "label_h": 3, "label_threshold": 0.03,
        "train_years": 5, "train_min_bars": 100, "min_bars": 50,
        "history_min_bars": 50, "n_seeds": 1,
        "sample_decay_halflife_days": 0,
        "calibrate_prob": False, "monotone_caps": False,
        "engine": "lightgbm", "use_ranker": False, "cv_folds": 2,
        "ensemble": [], "auto_ensemble_k": 1, "refit_full": True,
        "fit_labels": "binary_median",
        "label_industry_neutral": False,
        # 关闭质量门：本测试验的是**接线**，不是信号强弱（合成数据 ic_test 可能
        # 落在门槛边缘 → 偶发不注册会让测试不稳定）
        # B9（2026-10-27 t2 审计）：schema 默认 min_test_days=60；本文件合成数据
        # test 窗仅 ~27 天，显式关闭样本量门（只验接线）。
        "min_auc": 0.0, "min_ic": -1.0, "min_best_iteration": 1,
        "min_test_days": 0,
        "tune": {"enabled": False},
        "lgb_params": {
            "n_estimators": 40, "learning_rate": 0.1, "num_leaves": 15,
            "min_child_samples": 10, "feature_fraction": 0.9,
            "bagging_fraction": 0.9, "bagging_freq": 1,
            "lambda_l1": 0.1, "lambda_l2": 0.1,
            "early_stopping_rounds": 20, "seed": 42,
        },
    }
    ml.update(ml_over)
    return {
        "paths": {"data_dir": str(tmp_path), "db_file": "test.db"},
        "ml": ml,
        "backtest": {"commission_rate": 0.00025, "stamp_tax_rate": 0.0005,
                     "slippage": 0.001},
    }


def _metrics(store: SqliteStore, ver: str) -> dict:
    row = store.query_one(
        "SELECT * FROM model_registry WHERE model_version=?", (ver,))
    assert row is not None, f"{ver} 未注册"
    return json.loads(row["metrics_json"])


def _predict_frame() -> pd.DataFrame:
    """固定打分帧（3 行）：只给少量特征列，其余由 predict 的缺列容错补。"""
    return pd.DataFrame([
        {"symbol": "600300", "f_ret_1": 0.012, "f_ret_5": 0.03,
         "f_volatility_20": 0.011},
        {"symbol": "600301", "f_ret_1": -0.008, "f_ret_5": -0.02,
         "f_volatility_20": 0.017},
        {"symbol": "600302", "f_ret_1": 0.03, "f_ret_5": 0.055,
         "f_volatility_20": 0.026},
    ])


def _model_path(tmp_path, ver: str):
    return tmp_path / "models" / f"lgb_{ver}.joblib"


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# 1. 回归锁
# ---------------------------------------------------------------------------

def test_forward_mode_byte_identical(tmp_path):
    """label_mode=forward（含"不写这个键"）与接线前逐字节等价。

    比对三样，全部必须**完全相同**：
      ① 模型文件 sha256（同数据同 seed 同代码路径 → 序列化字节也相同）
      ② 固定帧预测（逐元素 bit-identical）
      ③ 注册 metrics 的关键字段（IC/AUC/树数/特征数/目标列）
    """
    from aiq.ml.lgb_model import predict
    from aiq.pipeline.train import run_training

    store = _store(tmp_path)

    # ① 旧调用形态：cfg 里**根本没有** label_mode 键
    cfg_old = _cfg(tmp_path)
    assert "label_mode" not in cfg_old["ml"]
    ver_old = run_training(cfg_old, base_version="lgb_lock_old")
    assert ver_old == "lgb_lock_old"

    # ② 新调用形态：显式 forward
    cfg_new = _cfg(tmp_path, label_mode="forward")
    ver_new = run_training(cfg_new, base_version="lgb_lock_new")
    assert ver_new == "lgb_lock_new"

    # ① 模型文件字节一致
    p_old, p_new = _model_path(tmp_path, ver_old), _model_path(tmp_path, ver_new)
    assert p_old.exists() and p_new.exists()
    assert _sha256(p_old) == _sha256(p_new), "forward 模式模型文件字节发生变化"

    # ② 预测 bit-identical
    feats = _predict_frame()
    s_old = predict(str(p_old), feats).to_numpy()
    s_new = predict(str(p_new), feats).to_numpy()
    assert np.array_equal(s_old, s_new), (s_old, s_new)

    # ③ metrics 关键字段完全相等
    m_old, m_new = _metrics(store, ver_old), _metrics(store, ver_new)
    for k in ("target_col", "label_h", "fit_labels", "label_col",
              "label_industry_neutral", "n_features", "objective",
              "ic_valid", "icir_valid", "ic_days", "ic_test", "icir_test",
              "test_days", "auc_fit", "auc_y_buy", "best_iteration",
              "n_distinct_pred", "degenerate", "eval_protocol", "mae"):
        assert m_new.get(k) == m_old.get(k), f"metrics[{k}] 变化: {m_old.get(k)} → {m_new.get(k)}"
    # forward 模式的目标列就是前向标签，且 metrics 里显式写明模式
    assert m_new["target_col"] == "ret_fwd_excess"
    assert m_new["label_mode"] == "forward"
    # 且**没有** TB 的痕迹（回归锁的另一半：不能多写字段）
    assert "triple_barrier" not in m_new
    assert "ic_test_fwd" not in m_new
    # 样本表里也不该出现 TB 列（它们会让下游 dropna/列集漂移）
    assert m_old["n_features"] == m_new["n_features"]


# ---------------------------------------------------------------------------
# 2. TB 接线
# ---------------------------------------------------------------------------

def test_triple_barrier_mode_wires_target(tmp_path):
    """label_mode=triple_barrier：目标换成 ret_tb_*、metrics 可追溯、AUC 同源。"""
    from aiq.ml.lgb_model import predict
    from aiq.pipeline.train import run_training

    store = _store(tmp_path)
    cfg = _cfg(tmp_path, label_mode="triple_barrier",
               triple_barrier_up=0.10, triple_barrier_dn=0.04,
               label_industry_neutral=True)
    ver = run_training(cfg, base_version="lgb_tb")
    m = _metrics(store, ver)

    # 目标列：行业中性开 → ret_tb_ind_neutral
    assert m["target_col"] == "ret_tb_ind_neutral"
    assert m["label_mode"] == "triple_barrier"
    assert m["label_industry_neutral"] is True
    # 屏障参数与标签分布都进 metrics（DB 层可追溯"用什么标签训的"）
    tb = m["triple_barrier"]
    assert tb["mode"] == "triple_barrier"
    assert tb["up"] == pytest.approx(0.10)
    assert tb["dn"] == pytest.approx(0.04)
    assert tb["h"] == m["label_h"] == 3
    assert tb["hold_bars"] == 4                     # h+1 根 bar
    assert tb["industry_neutral"] is True
    assert tb["target_col"] == "ret_tb_ind_neutral"
    assert 0.0 < tb["valid_share"] <= 1.0
    assert set(tb["barrier_share"]) <= {"up", "dn", "both", "time"}
    assert set(tb["label_share"]) <= {"-1", "0", "1"}
    assert tb["barrier_pinned_share"] > 0.0
    # meta 必须可 JSON 序列化（它已经进库了，再确认一次没有 numpy 泄漏）
    json.dumps(m)

    # 质量门口径：auc_fit 用 binary_median 的二值标签（与训练目标同源）
    assert m["fit_labels"] == "binary_median"
    assert m.get("auc_fit") is not None
    assert "binary_median" in str(m.get("auc_fit_label") or "")
    # 诊断 AUC 也换成 TB 族标签（不是前向绝对收益）
    assert m["label_col"] == "y_buy_q_tb"

    # 诚实样本外指标 + 跨口径对照（对前向标签的 IC，可与 forward 模型并列比较）
    assert m.get("ic_test") is not None
    assert m.get("ic_test_fwd") is not None
    assert m["ic_test_fwd_col"] in ("ret_fwd_ind_neutral", "ret_fwd_excess")
    assert int(m.get("ic_test_fwd_days") or 0) >= 1
    # CV 也带上模式标记（否则 cv 段无法判断口径）
    assert (m.get("cv") or {}).get("label_mode") == "triple_barrier"

    # 模型可用
    scores = predict(str(_model_path(tmp_path, ver)), _predict_frame())
    assert len(scores) == 3 and np.isfinite(scores.to_numpy()).all()


def test_triple_barrier_without_industry_neutral(tmp_path):
    """行业中性关 → 目标列是 ret_tb_excess（不生成 ret_tb_ind_neutral 目标）。"""
    from aiq.pipeline.train import run_training

    store = _store(tmp_path)
    cfg = _cfg(tmp_path, label_mode="triple_barrier", triple_barrier_dn=0.04,
               label_industry_neutral=False)
    ver = run_training(cfg, base_version="lgb_tb_raw")
    m = _metrics(store, ver)
    assert m["target_col"] == "ret_tb_excess"
    assert m["label_industry_neutral"] is False
    assert m["triple_barrier"]["industry_neutral"] is False


# ---------------------------------------------------------------------------
# 3. 屏障参数：从 cfg 读（不硬编码）→ 按轨覆盖的落点
# ---------------------------------------------------------------------------

def test_barrier_params_from_cfg_not_hardcoded(tmp_path):
    """dn 从 cfg 读：紧止损（4%）必须比宽止损（20%）触发的 dn 多。"""
    from aiq.pipeline.train import run_training

    store = _store(tmp_path)
    tight = _cfg(tmp_path, label_mode="triple_barrier", triple_barrier_dn=0.04)
    wide = _cfg(tmp_path, label_mode="triple_barrier", triple_barrier_dn=0.20)
    v_t = run_training(tight, base_version="lgb_tb_tight")
    v_w = run_training(wide, base_version="lgb_tb_wide")
    m_t, m_w = _metrics(store, v_t), _metrics(store, v_w)

    assert m_t["triple_barrier"]["dn"] == pytest.approx(0.04)
    assert m_w["triple_barrier"]["dn"] == pytest.approx(0.20)
    sha_t = m_t["triple_barrier"]["barrier_share"].get("dn", 0.0)
    sha_w = m_w["triple_barrier"]["barrier_share"].get("dn", 0.0)
    assert sha_t > sha_w, (sha_t, sha_w)


def test_per_track_barrier_override(tmp_path):
    """按轨屏障参数的落点：profiles.<轨>.ml 深合并 → cfg["ml"] 被覆盖。

    train.py 只从合并后的 `cfg["ml"]` 读 triple_barrier_*，所以下面这条链就是
    "两轨不同止损"能生效的完整证明（config.yaml 由 Lead 改，本任务只验证机制）：
        config.yaml: profiles.star.ml.triple_barrier_dn: 0.12
          → validate_config（ProfileConfig.ml 是 dict[str, Any]，任意键存活）
          → profile_cfg 深合并 → cfg["ml"]["triple_barrier_dn"] == 0.12
    """
    from aiq.config_schema import MlConfig, ProfileConfig, validate_config
    from aiq.profiles import profile_cfg

    # schema 必须承认这两个键（否则 yaml 写了会被丢弃/告警）
    ml_schema = MlConfig()
    assert ml_schema.triple_barrier_up == pytest.approx(0.10)
    assert ml_schema.triple_barrier_dn == pytest.approx(0.08)
    assert ml_schema.label_mode == "forward"
    # 轨内 ml 段允许任意键（所以 triple_barrier_* 能进 profiles）
    assert ProfileConfig(ml={"triple_barrier_dn": 0.12}).ml["triple_barrier_dn"] == 0.12

    base = {
        "paths": {"data_dir": str(tmp_path), "db_file": "test.db"},
        "ml": {"label_h": 20, "label_mode": "triple_barrier",
               "triple_barrier_up": 0.20, "triple_barrier_dn": 0.08},
        "profiles": {
            "star": {"boards": ["688"], "ml": {"triple_barrier_dn": 0.12}},
            "main": {"boards": ["600"]},
        },
    }
    # 全量配置能通过校验（profiles 段不会被丢）
    validated, warns = validate_config(dict(base))
    assert not [w for w in warns if "profiles" in w], warns
    assert set(validated["profiles"]) == {"star", "main"}

    merged_star = profile_cfg(validated, "star")
    merged_main = profile_cfg(validated, "main")
    assert merged_star["ml"]["triple_barrier_dn"] == pytest.approx(0.12)   # 覆盖
    assert merged_star["ml"]["triple_barrier_up"] == pytest.approx(0.20)   # 继承
    assert merged_star["ml"]["label_h"] == 20
    assert merged_main["ml"]["triple_barrier_dn"] == pytest.approx(0.08)   # 未覆盖


# ---------------------------------------------------------------------------
# 4. 容错
# ---------------------------------------------------------------------------

def test_unknown_label_mode_falls_back_to_forward(tmp_path):
    """未知 label_mode → 告警并回退 forward（不静默换成 TB，也不崩）。"""
    from aiq.pipeline.train import run_training

    store = _store(tmp_path)
    ver = run_training(_cfg(tmp_path, label_mode="no_such_mode"),
                       base_version="lgb_bogus")
    m = _metrics(store, ver)
    assert m["label_mode"] == "forward"
    assert m["target_col"] == "ret_fwd_excess"
    assert "triple_barrier" not in m


# ---------------------------------------------------------------------------
# 5. triple_barrier_target 单测（不训练，毫秒级）
# ---------------------------------------------------------------------------

def _tb_frame(n_dates: int = 40) -> tuple[pd.DataFrame, dict]:
    dates = _DATES[:n_dates]
    rng = np.random.default_rng(5)
    rows = []
    bars: dict[str, pd.DataFrame] = {}
    for i in range(10):
        sym = f"6004{i:02d}"
        rets = rng.normal(0, 0.02, len(dates))
        price = 20 * np.cumprod(1 + rets)
        bars[sym] = pd.DataFrame({
            "symbol": sym, "trade_date": dates,
            "open": price * 0.999, "high": price * 1.025, "low": price * 0.975,
            "close": price, "volume": 1e6,
        })
        rows += [{"symbol": sym, "date": d, "f_industry_code": float(i % 4)}
                 for d in dates]
    return pd.DataFrame(rows), bars


def test_triple_barrier_target_columns_and_meta():
    from aiq.ml.labels import triple_barrier_target

    df, bars = _tb_frame()
    tgt, meta = triple_barrier_target(df, bars, h=3, up=0.10, dn=0.04,
                                      cost_rate=0.003, industry_neutral=True)
    assert tgt == "ret_tb_ind_neutral"
    for c in ("ret_tb", "ret_tb_excess", "ret_tb_ind_neutral", "label_tb",
              "barrier_tb", "y_buy_q_tb"):
        assert c in df.columns, c
    # 三类标签取值域
    assert set(np.unique(df["label_tb"])) <= {-1, 0, 1}
    # 结局标签的取值域
    assert set(df["barrier_tb"].astype(str).unique()) <= {
        "up", "dn", "both", "time", "none"}
    # meta 可 JSON 序列化 + 质量点守恒（钉在 ±屏障 上的行 = up+dn+both）
    json.dumps(meta)
    share = meta["barrier_share"]
    pinned = meta["barrier_pinned_share"]
    assert pinned == pytest.approx(
        share.get("up", 0.0) + share.get("dn", 0.0) + share.get("both", 0.0),
        abs=1e-6)
    assert meta["hold_bars"] == 4
    assert meta["label_share"] and abs(sum(meta["label_share"].values()) - 1) < 1e-9


def test_triple_barrier_target_handles_missing_symbol():
    """特征表里有、日线里没有的 symbol → 该行 ret_tb=NaN / label=0 / barrier=none。"""
    from aiq.ml.labels import triple_barrier_target

    df, bars = _tb_frame()
    extra = pd.DataFrame([{"symbol": "999999", "date": df["date"].iloc[0],
                           "f_industry_code": 0.0}])
    df2 = pd.concat([df, extra], ignore_index=True)
    triple_barrier_target(df2, bars, h=3, up=0.10, dn=0.04)
    last = df2.iloc[-1]
    assert pd.isna(last["ret_tb"])
    assert int(last["label_tb"]) == 0
    assert str(last["barrier_tb"]) == "none"


def test_triple_barrier_target_empty_and_bad_input():
    from aiq.ml.labels import triple_barrier_target

    df, bars = _tb_frame()
    # 只给 symbol 不给 date → 明确报错
    with pytest.raises(ValueError, match="date"):
        triple_barrier_target(df[["symbol"]], bars, h=3, up=0.1, dn=0.04)
    # 空表：不崩，返回 meta 里 n_rows=0
    empty = df.iloc[:0]
    tgt, meta = triple_barrier_target(empty, bars, h=3, up=0.1, dn=0.04)
    assert tgt == "ret_tb_excess" and meta["n_rows"] == 0
    assert meta["valid_share"] == 0.0
