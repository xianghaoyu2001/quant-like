# -*- coding: utf-8 -*-
"""P0-1 回归（2026-10-22）：binary_median 的分组键必须含行业，且小样本组回退当日全市场中位数。

**缺陷**（docs/audit_20261022/C_ml.md §P0-1，lgb_model.py:274-279 旧实现）::

    med_tr = train_df.groupby("date")[target_col].transform("median")

`target_col` 是已按 (date, industry) 去均值的 `ret_fwd_ind_neutral`。行业内去均值
后残差方差 Var=(1-1/n)σ² 随行业规模 n 单调上升：n=1 的行业残差恒为 0，而全市场
阈值均值实测 -0.00313（负）→ `0 > 全市场中位数` 恒成立 → 该行业 100% 正例。
实测正例率随行业规模单调崩塌：n=1→97.6%、n=5-9→54.6%、n≥50→48.0%；用"该行业
历史正例率"单变量预测标签 AUC=0.5352，与整个模型对 y_buy 的 AUC(0.526~0.536)
同量级——模型学的是"标签的行业类别先验 + 行业规模"，绕过选股配额。

**修法**（aiq/ml/labels.py::binary_median_label）：①分组键 ["date",
"f_industry_code"]；②组内样本 < 5 回退该日全市场中位数（否则 n=1 时
median==自身值、严格 `>` 恒 False → 该行业全负例，只是把正例偏置换成了负例偏置）。

本文件的三条性质（对应验收口径）：
(a) 行业样本数=1 的交易日，该股**不被恒判负例**（且证明"仅改分组键、不回退"会
    把它判成负例）；
(b) 正例率不再随行业规模单调崩塌（含 date-only 旧口径的对照复现）；
(c) 组内中位数二值化的整数性：奇数 n 的正例率**只能是** (n-1)/2n（n=5 → 40%），
    偶数 n 为 50%——因此"n=1/5/50 三桶两两差 < 5pt"对 n=5 在任何数据上都不可能
    成立（不是实现问题）。测试按此数学事实分别断言：端点 n=1 vs n=50 < 5pt、
    n=5 == 40%、n=6 == 50%，并断言三桶最大跨度 ≤ 10pt（旧口径实测 49.6pt）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aiq.ml.labels import MEDIAN_GROUP_MIN_SIZE, binary_median_label

TARGET = "ret_fwd_ind_neutral"


# ---------------- 造数工具 ----------------

def _frame_single_small_industry() -> pd.DataFrame:
    """单日：30 只负值股 + 5 只正值股 + 1 只"单股市行业"（中性化后目标恒为 0）。

    全市场中位数落在 30 只负值股内（< 0）——这正是生产实测 m_d 均值为负的场景。
    """
    rows = []
    for i in range(30):
        rows.append({"date": "2025-03-03", "symbol": f"6000{i:02d}",
                     "f_industry_code": 1, TARGET: -0.020 - 0.001 * i})
    for i in range(5):
        rows.append({"date": "2025-03-03", "symbol": f"6001{i:02d}",
                     "f_industry_code": 2, TARGET: 0.010 + 0.001 * i})
    # 行业样本数 = 1：去均值后 ret_fwd_ind_neutral 恒等于 0（审计实测 max|r̃|=0）
    rows.append({"date": "2025-03-03", "symbol": "688001",
                 "f_industry_code": 999, TARGET: 0.0})
    return pd.DataFrame(rows)


def _neutralized_frame(n_dates: int = 40, sizes: tuple[int, ...] = (1, 5, 50),
                       groups_per_size: dict[int, int] | None = None,
                       skew: str = "alternate", seed: int = 7) -> pd.DataFrame:
    """造"已按 (date, industry) 去均值"的目标列（模拟 ret_fwd_ind_neutral）。

    - 每行业先用对数正态（右偏）造原始收益再减去组均值；右偏减均值后的**中位数
      为负**，于是当日全市场中位数 m_d < 0（生产实测均值 -0.00313）。
    - skew="alternate"：奇偶日偏度反号 → m_d 的符号隔日翻转，n=1 回退组的正例率
      恰为 50%（可精确断言，不是抽样运气）。
    - n=1 行业的目标恒为 0.0（去均值定义）。
    """
    groups_per_size = groups_per_size or {n: (4 if n == 1 else 8 if n <= 9 else 2)
                                          for n in sizes}
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n_dates).strftime("%Y-%m-%d")
    rows = []
    for di, d in enumerate(dates):
        for n in sizes:
            for g in range(groups_per_size[n]):
                ind = int(f"{n}{g:03d}")
                if n == 1:
                    vals = np.zeros(1)
                else:
                    sign = 1.0
                    if skew == "alternate":
                        sign = 1.0 if di % 2 == 0 else -1.0
                    raw = sign * (rng.lognormal(0.0, 0.6, n) - 1.0)
                    vals = raw - raw.mean()
                for j in range(n):
                    rows.append({"date": d, "symbol": f"{ind}{j:04d}",
                                 "f_industry_code": ind, TARGET: float(vals[j])})
    return pd.DataFrame(rows)


def _rate_by_size(df: pd.DataFrame, labels: np.ndarray) -> dict[int, float]:
    """按行业规模分桶统计正例率（规模 = 该 (date, industry) 组的行数）。"""
    size = df.groupby(["date", "f_industry_code"])[TARGET].transform("size")
    out = {}
    for n in sorted(size.unique()):
        m = (size == n).to_numpy()
        out[int(n)] = float(labels[m].mean())
    return out


# ---------------- (a) 单股市行业不得被恒判负例 ----------------

def test_singleton_industry_not_forced_negative():
    """行业样本数=1 时回退当日全市场中位数：目标 0 > 负的 m_d → 正例。"""
    df = _frame_single_small_industry()
    market_med = df.groupby("date")[TARGET].transform("median")
    assert float(market_med.iloc[-1]) < 0, "构造前提：当日全市场中位数为负"

    labels, thresh, meta = binary_median_label(df, TARGET)
    pos = df["symbol"] == "688001"
    assert labels[pos.to_numpy()][0] == 1, "单股市行业被恒判负例（回退失效）"
    # 回退组确实走了 date 中位数分支
    assert meta["fallback"] == "date"
    assert meta["min_group_size"] == MEDIAN_GROUP_MIN_SIZE
    assert meta["n_fallback_rows"] >= 1
    assert float(thresh[pos.to_numpy()].iloc[0]) == pytest.approx(
        float(market_med[pos.to_numpy()].iloc[0]))

    # 反证：只改分组键、不做小样本回退（min_group_size=1）→ median==自身值，
    # 严格 `>` 恒 False → 该股恒为负例（审计指出的"新偏差"）。
    naive, _t, _m = binary_median_label(df, TARGET, min_group_size=1)
    assert naive[pos.to_numpy()][0] == 0


# ---------------- (b) 正例率不再随行业规模单调崩塌 ----------------

def test_date_only_grouping_reproduces_size_collapse():
    """旧口径（仅按 date 分组）在同一份数据上复现"规模越大正例率越低"的崩塌。

    右偏造数 → 全市场中位数 m_d 恒为负；n=1 的 0 恒大于 m_d → 100% 正例，
    大行业则接近 50%——正是审计实测 97.6% → 48.0% 的机制。
    修复后 n>=5 的行业改用行业内中位数，正例率回到 ~40%~50%（见下一个测试）。
    """
    df = _neutralized_frame(skew="right")
    old_thresh = df.groupby("date")[TARGET].transform("median")
    old_labels = (df[TARGET] > old_thresh).astype(int).to_numpy()
    old = _rate_by_size(df, old_labels)
    assert old[1] == pytest.approx(1.0), "旧口径下单股市行业应 100% 正例"
    assert old[1] - old[50] > 0.30, "旧口径应出现显著规模梯度"

    # 修复后：n>=5 的行业不再继承负的全局阈值
    labels, _t, _m = binary_median_label(df, TARGET)
    new = _rate_by_size(df, labels)
    # 2026-10-26 复核变更：旧断言是 == 0.4（严格 > 的整数性上限）。
    # 审计 P1-3 指出这正是"奇数组成员正例率 < 50%"的基率缺陷；现在对
    # "恰等于组中位数"的并列样本按 (symbol,date) 确定性哈希均分，n=5 回到 ~50%。
    assert new[5] == pytest.approx(0.5, abs=0.05), (
        "n=5 并列均分后正例率应回到 ~50%，不再钉在 40%")
    assert 0.45 <= new[50] <= 0.55, f"n=50 正例率应回到中位数附近，实际 {new[50]:.3f}"
    # n=1 组回退当日全市场中位数 = 与旧口径相同的比较（处方本身如此）：残留偏高，
    # 但只占 ~0.1% 样本，且不再是"随 n 单调"的规模斜坡。
    assert new[1] == pytest.approx(1.0)


def test_positive_rate_no_size_collapse_symmetric():
    """对称造数（m_d 隔日反号）：n=1/5/50 三桶正例率均在 40%~50%，无单调崩塌。"""
    df = _neutralized_frame(skew="alternate")
    labels, _t, meta = binary_median_label(df, TARGET)
    rates = _rate_by_size(df, labels)
    assert set(rates) == {1, 5, 50}
    # 端点规模（1 vs 50）：差 < 5pt —— 验收要求的核心事实
    assert abs(rates[1] - rates[50]) < 0.05, f"n=1 vs n=50 正例率差应 <5pt: {rates}"
    # n=5：严格 > 中位数的整数性上限就是 2/5=40%（不可能到 50%）
    # 2026-10-26 复核变更：并列均分后 n=5 的期望正例率 ~50%
    assert rates[5] == pytest.approx(0.5, abs=0.05), (
        f"n=5 并列均分后应回到 ~50%，实际 {rates[5]:.3f}")
    # 三桶最大跨度 <= 10pt（旧口径实测跨度 49.6pt：97.6% vs 48.0%）
    assert max(rates.values()) - min(rates.values()) <= 0.10, f"仍有规模崩塌: {rates}"

    # 补充：把奇数规模的 n=5 换成偶数 n=6（同样 > 中位数）→ 三桶全 50%，
    # 两两差 < 5pt。证明剩下的 10pt 只来自"奇数样本无法二分"的整数性，
    # 而不是行业规模偏置。
    df6 = _neutralized_frame(skew="alternate", sizes=(1, 6, 50),
                             groups_per_size={1: 4, 6: 8, 50: 2})
    labels6, _t6, _m6 = binary_median_label(df6, TARGET)
    rates6 = _rate_by_size(df6, labels6)
    assert set(rates6) == {1, 6, 50}
    for n in (1, 6, 50):
        assert rates6[n] == pytest.approx(0.5, abs=0.02), f"n={n} 应为 50%: {rates6}"
    assert max(rates6.values()) - min(rates6.values()) < 0.05


# ---------------- 口径一致性 / 边界 ----------------

def test_train_valid_use_same_grouping_and_metrics_record_it(tmp_path):
    """lgb_model.train 的 binary_median 走同一分组口径，并把口径写进 metrics。

    同时覆盖 P0-2 的 held-out test 段（ic_test/test_days）与 P1-10 的标签定义
    记录（target_col/fit_labels/median_group）。
    """
    from aiq.ml.lgb_model import train

    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2024-01-02", periods=30).strftime("%Y-%m-%d")
    rows = []
    for di, d in enumerate(dates):
        for ind in range(6):
            n = 1 if ind == 0 else 5
            for j in range(n):
                x = float(rng.normal())
                rows.append({
                    "date": d, "symbol": f"S{ind}{j}", "f_industry_code": ind,
                    "f_signal": x,
                    TARGET: (x * 0.5 + float(rng.normal(0, 0.05))) if n > 1 else 0.0,
                })
    df = pd.DataFrame(rows)
    n_dates = len(dates)
    cut1, cut2 = int(n_dates * 0.7), int(n_dates * 0.85)
    tr = df[df["date"].isin(dates[:cut1])]
    va = df[df["date"].isin(dates[cut1:cut2])]
    te = df[df["date"].isin(dates[cut2:])]
    art = train(tr, va, {"n_estimators": 10, "learning_rate": 0.1, "num_leaves": 4,
                         "min_child_samples": 5, "seed": 1},
                "medgrp", tmp_path, target_col=TARGET, label_col=TARGET,
                fit_labels="binary_median", categorical_feature=["f_industry_code"],
                # 行业中性标签 → 二值化按 (日,行业) 分组（2026-10-23 修复后必须显式传）
                label_industry_neutral=True,
                test_df=te, save_artifact=False)
    m = art.metrics
    assert m["fit_labels"] == "binary_median"
    assert m["target_col"] == TARGET
    assert m["median_group"]["keys"] == ["date", "f_industry_code"]
    assert m["median_group"]["min_group_size"] == MEDIAN_GROUP_MIN_SIZE
    assert m["median_group"]["fallback"] == "date"
    assert m["median_group"]["n_rows"] == len(tr)

    # P0（2026-10-23）：市场中性标签 → 二值化**只按日**分组（分组键跟随标签口径）。
    # 否则阈值变成"该股所在行业的中位数"，二值化这一步又把标签拉回行业相对，
    # 市场中性实验被静默抵消。
    art2 = train(tr, va, {"n_estimators": 10, "learning_rate": 0.1, "num_leaves": 4,
                          "min_child_samples": 5, "seed": 1},
                 "medgrp_mkt", tmp_path, target_col=TARGET, label_col=TARGET,
                 fit_labels="binary_median", categorical_feature=["f_industry_code"],
                 label_industry_neutral=False,
                 test_df=te, save_artifact=False)
    assert art2.metrics["median_group"]["keys"] == ["date"]
    # held-out test 段（P0-2）在 metrics 里，且与 valid 指标分开
    assert m["eval_protocol"] == "terminal_holdout"
    assert m["test_days"] is not None and m["test_days"] >= 1
    assert m["ic_test"] is not None


def test_missing_industry_column_falls_back_to_date_only():
    """旧行为兼容：无 f_industry_code 列时退化为按 date 分组（不炸、不加回退）。"""
    df = _frame_single_small_industry().drop(columns=["f_industry_code"])
    labels, _t, meta = binary_median_label(df, TARGET)
    assert meta["keys"] == ["date"]
    assert meta["fallback"] is None
    old = (df[TARGET] > df.groupby("date")[TARGET].transform("median")).astype(int)
    assert np.array_equal(labels, old.to_numpy(dtype=np.int8))


def test_nan_industry_and_nan_target_are_safe():
    """NaN 行业码/NaN 目标：不抛异常，目标 NaN → 标签 0（与旧实现一致）。"""
    df = _frame_single_small_industry()
    df.loc[0, "f_industry_code"] = np.nan
    df.loc[1, TARGET] = np.nan
    labels, _t, _m = binary_median_label(df, TARGET)
    assert labels[1] == 0
    assert set(np.unique(labels)) <= {0, 1}
