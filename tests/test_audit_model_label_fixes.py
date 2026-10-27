# -*- coding: utf-8 -*-
"""2026-10-27 t2 审计修复回归：B4/B5/B7/B8/B9/B10。

对应审计报告 E:\\西西弗斯\\audit\\t2-model-label.md（R12/R13 的端到端回归在
tests/test_train_refit.py 末尾，复用其 train_store fixture）：

  B4/B5 质量门 IC 口径改为"部署优先"（ic_test_refit → ic_test_selection →
        ic_test → ic_valid）+ min_test_days 生效（默认 60）
  B7    板块感知行业中性化 label_board_neutral（默认 false = 旧行为逐字节不变）
  B8    profile 覆盖后 drop_features_extra 仍生效（_feature_drop_list 纯函数）
  B9    schema 默认值（min_ic 0.05 / min_test_days 60）+ 六个新键 + data 段校验
  B10   full_audit 不信任 DB 的 label_terminal_date，按 train_end+h+1 重算
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aiq.ml.labels import binary_median_label, board_values

TARGET = "ret_fwd_ind_neutral"


# ---------------------------------------------------------------------------
# B9：schema 默认值 + 新键 + data 段校验
# ---------------------------------------------------------------------------

def test_schema_defaults_b9():
    from aiq.config_schema import AppConfig, BacktestConfig, MlConfig

    ml = MlConfig()
    assert ml.min_ic == pytest.approx(0.05), "B9：min_ic 默认应为 0.05"
    assert ml.min_test_days == 60, "B9：min_test_days 默认应为 60"
    assert ml.min_critical_coverage == pytest.approx(0.5)
    assert ml.critical_coverage_fatal is False
    assert ml.label_board_neutral is False

    bt = BacktestConfig()
    assert bt.live_universe_parity is False
    assert bt.legacy_model_buffer is False
    assert bt.cap_new_opens is True, "lead 已加的键必须保留"

    app = AppConfig()
    assert app.data.qfq_backfill_days == 90


def test_validate_config_data_section_b9():
    from aiq.config_schema import validate_config

    cfg, warns = validate_config({"data": {"qfq_backfill_days": 120}})
    assert cfg["data"]["qfq_backfill_days"] == 120
    assert not any("data.qfq_backfill_days" in w for w in warns)

    _cfg, warns2 = validate_config({"data": {"not_a_key": 1}})
    assert any("data.not_a_key" in w for w in warns2), (
        "data 段未知键必须被 validate_config 告警（否则拼错键静默忽略）")


# ---------------------------------------------------------------------------
# B4/B5：质量门 IC 口径（部署优先）+ min_test_days
# ---------------------------------------------------------------------------

def test_quality_gate_prefers_deployed_ic():
    from aiq.pipeline.train import _quality_gate

    cfg = {"ml": {"min_ic": 0.05, "min_test_days": 60,
                  "min_auc": 0.50, "min_best_iteration": 1}}
    base = {"auc_fit": 0.55, "best_iteration": 5}

    # ① 部署口径 ic_test_refit 优先：即使选择模型 ic=0.03 也放行
    assert _quality_gate({**base, "ic_test_refit": 0.11,
                          "ic_test_refit_days": 100,
                          "ic_test_selection": 0.03, "test_days": 100},
                         cfg) is None
    # ② 部署文件 IC 低于阈值 → 拒绝（不回退到更高的 selection IC）
    _r = _quality_gate({**base, "ic_test_refit": 0.04,
                        "ic_test_refit_days": 100,
                        "ic_test_selection": 0.12, "test_days": 100}, cfg)
    assert _r and "ic_test_refit" in _r
    # ③ refit 缺失 → 回退 selection（新键）/ 旧键 ic_test（兼容）
    assert _quality_gate({**base, "ic_test_selection": 0.12,
                          "test_days": 100}, cfg) is None
    assert _quality_gate({**base, "ic_test": 0.12,
                          "test_days": 100}, cfg) is None
    # ④ min_test_days 用"与指标配套"的天数：refit 天数不足 → 拒绝
    _d = _quality_gate({**base, "ic_test_refit": 0.11,
                        "ic_test_refit_days": 20, "test_days": 100}, cfg)
    assert _d and "min_test_days" in _d
    # ⑤ 空 cfg 取 schema 默认：min_ic=0.05 / min_test_days=60
    assert _quality_gate({**base, "ic_test_refit": 0.04,
                          "ic_test_refit_days": 100}, {}) is not None
    assert _quality_gate({**base, "ic_test_refit": 0.11,
                          "ic_test_refit_days": 59}, {}) is not None
    assert _quality_gate({**base, "ic_test_refit": 0.11,
                          "ic_test_refit_days": 60}, {}) is None


# ---------------------------------------------------------------------------
# B7：板块感知行业中性化
# ---------------------------------------------------------------------------

def test_board_values_mapping():
    got = board_values(["688001", "689009", "300001", "301001",
                        "600000", "000001", "920001"])
    assert got.tolist() == ["star", "star", "gem", "gem",
                            "main", "main", "main"]


def _board_frame() -> pd.DataFrame:
    rows = []
    for sym, v in (("600001", 1.0), ("600002", 2.0), ("600003", 4.0),
                   ("688001", 10.0), ("688002", 11.0), ("688003", 12.0)):
        rows.append({"date": "2025-03-03", "symbol": sym,
                     "f_industry_code": 1, TARGET: v})
    return pd.DataFrame(rows)


def test_binary_median_board_neutral_groups_by_board():
    df = _board_frame()
    old, _t, m_old = binary_median_label(df, TARGET, min_group_size=1)
    assert m_old["keys"] == ["date", "f_industry_code"]
    assert m_old["board_neutral"] is False
    # 全组中位数 = (4+10)/2 = 7 → 主板 3 只全 0，科创 3 只全 1
    assert old.tolist() == [0, 0, 0, 1, 1, 1]

    new, _t2, m_new = binary_median_label(df, TARGET, min_group_size=1,
                                          board_neutral=True)
    assert m_new["keys"] == ["date", "f_industry_code", "board"]
    assert m_new["board_neutral"] is True
    # 各板块内中位数：main=2 → [0,0,1]；star=11 → [0,0,1]
    assert new.tolist() == [0, 0, 1, 0, 0, 1]


def test_binary_median_board_neutral_without_symbol_falls_back():
    df = _board_frame().drop(columns=["symbol"])
    _labels, _t, meta = binary_median_label(df, TARGET, min_group_size=1,
                                            board_neutral=True)
    assert meta["board_neutral"] is False
    assert meta["keys"] == ["date", "f_industry_code"], "缺 symbol 应回退旧口径"


def test_lgb_train_board_neutral_and_ic_test_selection(tmp_path):
    """B7 接线 + B4 metrics 别名：train() 落的 metrics 字段必须自证口径。"""
    from aiq.ml.lgb_model import train

    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2025-01-02", periods=60).strftime("%Y-%m-%d")
    syms = [f"6001{i:02d}" for i in range(6)] + [f"6880{i:02d}" for i in range(6)]
    rows = []
    for d in dates:
        for i, s in enumerate(syms):
            rows.append({"symbol": s, "date": d,
                         "f_a": rng.normal(), "f_b": rng.normal(),
                         "f_industry_code": i % 3,
                         "ret_fwd_excess": rng.normal(0, 0.02),
                         "y_buy": float(rng.random() > 0.5)})
    df = pd.DataFrame(rows)
    tr = df[df["date"] < dates[40]].reset_index(drop=True)
    va = df[(df["date"] >= dates[40]) & (df["date"] < dates[50])].reset_index(drop=True)
    te = df[df["date"] >= dates[50]].reset_index(drop=True)
    params = {"n_estimators": 5, "learning_rate": 0.1, "num_leaves": 3,
              "min_child_samples": 2, "early_stopping_rounds": 0}
    art = train(tr, va, params, "t_b7", tmp_path,
                target_col="ret_fwd_excess", fit_labels="binary_median",
                categorical_feature=["f_industry_code"], test_df=te,
                median_group_min_size=2, label_industry_neutral=True,
                label_board_neutral=True, n_seeds=1, save_artifact=False)
    m = art.metrics
    assert m["label_board_neutral"] is True
    assert "board" in m["median_group"]["keys"], (
        f"board_neutral=true 时二值化 keys 应含 board: {m['median_group']['keys']}")
    assert m["ic_test_selection"] == m["ic_test"], (
        "B4：ic_test_selection 必须与 ic_test 同值（旧键兼容别名）")


# ---------------------------------------------------------------------------
# B8：profile 覆盖后 drop_features/_extra 仍生效
# ---------------------------------------------------------------------------

def test_feature_drop_list_after_profile_merge():
    from aiq.pipeline.train import _feature_drop_list
    from aiq.profiles import profile_cfg

    base = {"ml": {"drop_features": ["f_a"],
                   "drop_features_extra": ["f_b", "f_missing"]},
            "profiles": {"star": {"ml": {"drop_features": ["f_c"]}}}}
    merged = profile_cfg(base, "star")
    assert merged["ml"]["drop_features"] == ["f_c"], "profile 应整体覆盖 list"
    assert merged["ml"]["drop_features_extra"] == ["f_b", "f_missing"]

    got = _feature_drop_list(merged, ["f_a", "f_b", "f_c", "f_d"])
    assert got == ["f_c", "f_b"], (
        "应在 profile 覆盖后的 ml 上取两键、过滤不存在的列、extra 不重复")


# ---------------------------------------------------------------------------
# B10：full_audit 不信任 DB 的 label_terminal_date
# ---------------------------------------------------------------------------

def test_label_terminal_check_recomputes_from_train_end():
    from aiq.common.calendar import next_trade_date
    from scripts.full_audit import _label_terminal_check

    # 生产实证：train_end=2025-11-20 的 h=20 标签终点 = 之后第 21 个交易日
    expected = "2025-11-20"
    for _ in range(21):
        expected = next_trade_date(expected, max_days=120).isoformat()
    assert expected == "2025-12-19"

    bad = _label_terminal_check("2025-11-20", 20, "2025-06-27")
    assert bad["suspect"] is True, "比 train_end 早 5 个月的旧脏值必须标 SUSPECT"
    assert bad["expected"] == expected, "不得信任 DB 脏值，按 train_end+h+1 重算"

    good = _label_terminal_check("2025-11-20", 20, expected)
    assert good["suspect"] is False
    assert _label_terminal_check(None, 20, expected)["suspect"] is False
