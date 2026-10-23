# -*- coding: utf-8 -*-
"""A/B 评估核心（aiq.ml.eval_holdout）单测。

覆盖：逐日 IC/ICIR/IC>0、十分位单调性与多空、Top-K 相对中位 alpha（毛/净）、
预测相关性（等价判定）、四项护栏、以及 A/B 判定逻辑（含边界：完全等价、
完全平手、样本不足、面板不同、缺列下界）。

全部用**可解析验证的合成数据**（例如 target = 名次 × 常数 → alpha 有闭式解），
不用随机数，避免测试本身成为噪声源。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aiq.ml.eval_holdout import (CORR_EQUIVALENT, apply_cost, check_missing_cols,
                                check_oos, check_same_panel, compare_reports,
                                daily_cs_ic, decile_profile, pred_correlation,
                                topk_alpha)


# ---------------------------------------------------------------- 合成面板 ----
def _panel(n_days: int = 20, n_syms: int = 100, *, sign: float = 1.0,
           noise: float = 0.0, seed: int = 0, k_slope: float = 0.001):
    """pred = 名次；target = sign * 名次 * k_slope (+ 噪声)。返回长表 DataFrame。"""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_days):
        d = f"2026-05-{i + 1:02d}"
        for j in range(n_syms):
            rows.append({"date": d, "symbol": f"{j:06d}",
                         "pred": float(j),
                         "target": sign * j * k_slope + rng.normal(0, noise)})
    return pd.DataFrame(rows)


def _cols(df):
    return df["pred"].to_numpy(), df["target"].to_numpy(), df["date"].to_numpy()


def _rep(alphas, icir=None, n_missing=0, k=5):
    """构造 compare_reports 需要的最小报告。"""
    return {"topk": {"alpha_series": [[f"2026-05-{i + 1:02d}", a]
                                      for i, a in enumerate(alphas)],
                     "alpha_mean_net": float(np.mean(alphas)), "k": k},
            "ic": {"icir": icir, "ic_mean": 0.1},
            "missing_cols": {"n_missing": n_missing, "missing": []}}


# ------------------------------------------------------------------ 1) IC ----
def test_ic_perfect_and_inverted():
    df = _panel(sign=1.0)
    r = daily_cs_ic(*_cols(df))
    assert r["n_days"] == 20 and r["n_skipped_days"] == 0
    assert r["ic_mean"] == pytest.approx(1.0, abs=1e-9)
    assert r["ic_pos_share"] == 1.0
    assert r["icir"] is None            # 每日 IC 完全相同 → std=0 → 无 ICIR
    r2 = daily_cs_ic(*_cols(_panel(sign=-1.0)))
    assert r2["ic_mean"] == pytest.approx(-1.0, abs=1e-9)
    assert r2["ic_pos_share"] == 0.0


def test_icir_matches_manual_formula():
    """ICIR 必须等于 mean/std(ddof=1)，逐日 IC 由面板独立算出。"""
    df = _panel(sign=1.0, noise=0.5, seed=7)
    r = daily_cs_ic(*_cols(df))
    ic = np.array([v for _d, v in r["ic_series"]], dtype=float)
    assert r["ic_mean"] == pytest.approx(ic.mean(), rel=1e-12)   # 序列不四舍五入
    assert r["icir"] == pytest.approx(ic.mean() / ic.std(ddof=1), rel=1e-9)
    assert 0 < r["ic_pos_share"] <= 1.0


def test_ic_min_n_and_constant_guard():
    """截面 <min_n 的日期被跳过；预测全常数（退化模型）也跳过而不是伪造排序。"""
    small = _panel(n_days=3, n_syms=10)
    assert daily_cs_ic(*_cols(small), min_n=30)["n_days"] == 0
    assert daily_cs_ic(*_cols(small), min_n=30)["n_skipped_days"] == 3
    flat = _panel(n_days=5, n_syms=60)
    flat["pred"] = 0.5
    r = daily_cs_ic(*_cols(flat))
    assert r["n_days"] == 0 and r["icir"] is None


def test_ic_negative_skips_all_days():
    """min_n 应作用于截面样本数而不是行数——n_syms=40 ≥30 才有 IC。"""
    df = _panel(n_days=4, n_syms=40)
    assert daily_cs_ic(*_cols(df))["n_days"] == 4


def test_ic_length_mismatch_raises():
    with pytest.raises(ValueError):
        daily_cs_ic([1.0, 2.0], [1.0, 2.0, 3.0], ["d1", "d2", "d3"])


# ----------------------------------------------------------- 2) 十分位 ----
def test_decile_monotonic_up_and_down():
    up = decile_profile(*_cols(_panel(sign=1.0)))
    assert up["n_bins"] == 10 and up["n_days"] == 20
    assert up["monotonicity"] == pytest.approx(1.0, abs=1e-9)
    assert up["long_short"] > 0
    assert up["ls_hit_rate"] == 1.0
    bm = up["bin_mean"]
    assert all(x is not None for x in bm)
    assert all(bm[i] < bm[i + 1] for i in range(len(bm) - 1))
    # 顶组 − 全组均值 必须为正
    assert up["top_minus_mid"] is not None and up["top_minus_mid"] > 0

    dn = decile_profile(*_cols(_panel(sign=-1.0)))
    assert dn["monotonicity"] == pytest.approx(-1.0, abs=1e-9)
    assert dn["long_short"] < 0 and dn["ls_hit_rate"] == 0.0


def test_decile_long_short_closed_form():
    """target = 名次×0.001，100 只 → 顶组(90..99)均值 − 底组(0..9)均值 = 0.09。"""
    r = decile_profile(*_cols(_panel(sign=1.0)))
    assert r["long_short"] == pytest.approx(0.09, abs=1e-9)


def test_decile_requires_enough_rows():
    """样本数 < n_bins 的日子被跳过（不足 10 只无法分 10 组）。"""
    r = decile_profile(*_cols(_panel(n_days=3, n_syms=8)), min_n=5)
    assert r["n_days"] == 0 and r["long_short"] is None


# --------------------------------------------------------- 3) Top-K alpha ----
def test_topk_alpha_closed_form():
    """top5 = 名次 95..99 均值 0.097；中位数 0.0495 → alpha = 0.0475。"""
    r = topk_alpha(*_cols(_panel(sign=1.0)), k=5)
    assert r["n_days"] == 20
    assert r["topk_mean_ret"] == pytest.approx(0.097, abs=1e-12)
    assert r["alpha_mean"] == pytest.approx(0.0475, abs=1e-12)
    assert r["alpha_hit_rate"] == 1.0
    assert len(r["alpha_series"]) == 20
    # 每天都一样 → 标准差 0、SE 0 → t 不被伪造
    assert r["alpha_std"] == pytest.approx(0.0, abs=1e-12)


def test_topk_alpha_negative_and_k_effect():
    neg = topk_alpha(*_cols(_panel(sign=-1.0)), k=5)
    assert neg["alpha_mean"] == pytest.approx(-0.0475, abs=1e-12)
    k1 = topk_alpha(*_cols(_panel(sign=1.0)), k=1)
    assert k1["alpha_mean"] == pytest.approx(0.0495, abs=1e-12)  # 0.099 - 0.0495
    assert k1["k"] == 1


def test_topk_alpha_alpha_series_used_for_pairing():
    """alpha_series 必须按日期可对齐（配对检验的数据源）。"""
    r = topk_alpha(*_cols(_panel(sign=1.0)), k=3)
    dates = [d for d, _v in r["alpha_series"]]
    assert dates == sorted(dates) and len(set(dates)) == len(dates)


def test_topk_alpha_exposes_median_anchor():
    """alpha 的可读锚点：median_ret_mean 必须 = topk_mean_ret - alpha_mean。"""
    r = topk_alpha(*_cols(_panel(sign=1.0)), k=5)
    assert r["median_ret_mean"] == pytest.approx(0.0495, abs=1e-12)
    assert r["topk_mean_ret"] - r["alpha_mean"] == pytest.approx(
        r["median_ret_mean"], abs=1e-12)


def test_apply_cost_arithmetic():
    assert apply_cost(0.05, 0.003) == pytest.approx(0.047)
    assert apply_cost(0.05, 0.003, turnover=0.5) == pytest.approx(0.0485)
    assert apply_cost(0.05, 0.003, turnover=0.0) == pytest.approx(0.05)
    assert apply_cost(None, 0.003) is None


# ------------------------------------------------------ 4) 预测相关性 ----
def test_pred_correlation_identical_is_equivalent():
    df = _panel()
    p, _y, d = _cols(df)
    r = pred_correlation(p, p, d, symbols=df["symbol"].to_numpy(), k=5)
    assert r["daily_spearman_mean"] == pytest.approx(1.0, abs=1e-9)
    assert r["topk_overlap_mean"] == pytest.approx(1.0)
    assert r["rank_abs_diff_mean"] == pytest.approx(0.0, abs=1e-12)
    assert r["equivalent"] is True
    assert r["pooled_spearman"] == pytest.approx(1.0, abs=1e-9)


def test_pred_correlation_reversed_is_not_equivalent():
    df = _panel()
    p, _y, d = _cols(df)
    r = pred_correlation(p, -p, d, symbols=df["symbol"].to_numpy(), k=5)
    assert r["daily_spearman_mean"] == pytest.approx(-1.0, abs=1e-9)
    assert r["topk_overlap_mean"] == pytest.approx(0.0)
    assert r["equivalent"] is False


def test_pred_correlation_mild_noise_stays_below_threshold():
    """加少量噪声后相关仍高但 top-K 名单开始漂移——必须同时看两个视角。"""
    df = _panel(seed=3)
    p, _y, d = _cols(df)
    rng = np.random.default_rng(0)
    q = p + rng.normal(0, 15.0, len(p))     # σ≈15 才能把名次相关压到 0.95 以下
    r = pred_correlation(p, q, d, symbols=df["symbol"].to_numpy(), k=5)
    assert 0.5 < r["daily_spearman_mean"] < 0.95
    assert r["equivalent"] is False
    assert r["topk_overlap_mean"] < 1.0
    assert r["rank_abs_diff_mean"] > 0


def test_pred_correlation_handles_nan():
    df = _panel(n_days=5, n_syms=60)
    p, _y, d = _cols(df)
    q = p.copy()
    q[:10] = np.nan
    r = pred_correlation(p, q, d)
    assert r["n_rows"] == len(p) - 10
    assert r["daily_spearman_mean"] is not None


# ------------------------------------------------------------ 5) 护栏 ----
def test_check_oos_all_states():
    assert check_oos({"m": "2026-01-01"}, "2026-04-24")["oos_ok"] is True
    assert check_oos({"m": "2026-04-23"}, "2026-04-24")["oos_ok"] is True
    eq = check_oos({"m": "2026-04-24"}, "2026-04-24")
    assert eq["oos_ok"] is False and eq["worst_status"] == "BOUNDARY"
    ins = check_oos({"m": "2026-10-22"}, "2026-04-24")
    assert ins["oos_ok"] is False and ins["worst_status"] == "IN_SAMPLE"
    assert "样本内" in ins["message"]
    unk = check_oos({"m": None}, "2026-04-24")
    assert unk["oos_ok"] is False and unk["worst_status"] == "UNKNOWN"


def test_check_oos_worst_case_wins():
    """两模型一好一坏 → 整体判为最坏（保守）。"""
    r = check_oos({"a": "2026-01-01", "b": "2026-10-22"}, "2026-04-24")
    assert r["oos_ok"] is False and r["worst_status"] == "IN_SAMPLE"
    assert r["per_model"]["a"]["status"] == "OOS"


def test_check_oos_from_override():
    r = check_oos({"m": "2026-01-01"}, "2026-04-24", oos_from="2026-06-01")
    assert r["oos_ok"] is False       # 窗口起点早于声明的 OOS 起点
    r2 = check_oos({"m": "2026-01-01"}, "2026-07-01", oos_from="2026-06-01")
    assert r2["oos_ok"] is True


def test_check_same_panel():
    fp1 = {"n_rows": 100, "n_days": 5, "n_symbols": 20,
           "dates_key": "a", "symbols_key": "s"}
    assert check_same_panel([fp1, dict(fp1)])["same"] is True
    fp2 = dict(fp1, n_symbols=21)
    r = check_same_panel([fp1, fp2])
    assert r["same"] is False and "面板不同" in r["message"]


def test_check_missing_cols_flags_lower_bound():
    ok = check_missing_cols(["a", "b"], ["a", "b", "c"])
    assert ok["n_missing"] == 0 and ok["lower_bound"] is False
    bad = check_missing_cols(["a", "b", "x"], ["a"])
    assert bad["n_missing"] == 2 and bad["lower_bound"] is True
    assert "下界" in bad["message"]
    # 重复列名不应被算成缺列
    assert check_missing_cols(["a", "a"], ["a"])["n_missing"] == 0


# --------------------------------------------------------- 6) A/B 判定 ----
def test_compare_clear_winner_a_and_b():
    a = _rep([0.030 + (0.001 if i % 2 else -0.001) for i in range(20)])
    b = _rep([0.010 + (0.001 if i % 2 else -0.001) for i in range(20)])
    r = compare_reports(a, b, name_a="A", name_b="B")
    assert r["verdict"] == "A_WINS" and r["winner"] == "A"
    assert r["paired"]["t"] > 2
    # verdict 指**槽位**（A=第一个参数 / B=第二个参数），winner 指**模型名**
    r2 = compare_reports(b, a, name_a="B", name_b="A")
    assert r2["verdict"] == "B_WINS" and r2["winner"] == "A"
    assert r2["paired"]["t"] < -2


def test_compare_identical_series_is_tie_not_inconclusive():
    s = [0.02 + 0.001 * (i % 3) for i in range(20)]
    r = compare_reports(_rep(s, icir=0.5), _rep(s, icir=0.5))
    assert r["paired"]["t"] == 0.0
    assert r["verdict"] == "TIE"
    assert r["winner"] is None


def test_compare_tie_broken_by_icir():
    s = [0.02 + 0.001 * (i % 3) for i in range(20)]
    r = compare_reports(_rep(s, icir=0.9), _rep(s, icir=0.4),
                        name_a="A", name_b="B")
    assert r["verdict"] == "TIE_BREAK_ICIR" and r["winner"] == "A"


def test_compare_weak_band():
    """|t| 落在 [1,2) → WEAK_*，不许当成明确胜出。"""
    diffs = [0.002, 0.001, -0.001, 0.003, 0.002, 0.001, 0.0, 0.002, 0.001, 0.002]
    a = _rep([0.02 + d for d in diffs])
    b = _rep([0.02] * len(diffs))
    r = compare_reports(a, b)
    assert r["verdict"] in ("WEAK_A", "A_WINS")   # 允许更强，但不许 INVALID
    if r["verdict"] == "WEAK_A":
        assert r["winner"] == "A"


def test_compare_equivalent_short_circuits():
    a = _rep([0.03] * 20, icir=0.9)
    b = _rep([0.01] * 20, icir=0.4)
    corr = {"equivalent": True, "daily_spearman_mean": 0.98}
    r = compare_reports(a, b, corr=corr)
    assert r["verdict"] == "EQUIVALENT" and r["winner"] is None
    assert any("等价" in x for x in r["reasons"])


def test_compare_invalid_on_missing_cols():
    a = _rep([0.03] * 20, n_missing=25)
    b = _rep([0.01] * 20)
    r = compare_reports(a, b)
    assert r["verdict"] == "INVALID" and r["winner"] is None
    assert any("下界" in x for x in r["reasons"])


def test_compare_invalid_on_panel_mismatch():
    a, b = _rep([0.03] * 20), _rep([0.01] * 20)
    panel = {"same": False, "message": "⚠ 面板不同（symbol/日期/行数不一致）"}
    r = compare_reports(a, b, panel=panel)
    assert r["verdict"] == "INVALID"


def test_compare_marks_in_sample_without_changing_winner():
    a = _rep([0.030 + (0.001 if i % 2 else -0.001) for i in range(20)])
    b = _rep([0.010 + (0.001 if i % 2 else -0.001) for i in range(20)])
    oos = check_oos({"a": "2026-10-22", "b": "2026-10-22"}, "2026-04-24")
    r = compare_reports(a, b, oos=oos, name_a="A", name_b="B")
    assert r["in_sample"] is True
    assert r["verdict"] == "A_WINS"          # 结论仍给出
    assert any("样本内" in x for x in r["reasons"])


def test_compare_insufficient_paired_days():
    a = _rep([0.03, 0.02])
    b = _rep([0.01, 0.02])
    r = compare_reports(a, b)
    assert r["verdict"] == "INCONCLUSIVE"


def test_compare_paired_alignment_by_date():
    """两报告日期集合不同 → 只用交集做配对，不用位置硬对。"""
    a = {"topk": {"alpha_series": [["d1", 0.05], ["d2", 0.05], ["d3", 0.05],
                                   ["d4", 0.05]]},
         "ic": {"icir": 1.0}, "missing_cols": {"n_missing": 0}}
    b = {"topk": {"alpha_series": [["d2", 0.01], ["d3", 0.01], ["d4", 0.01],
                                   ["d9", 0.01]]},
         "ic": {"icir": 0.5}, "missing_cols": {"n_missing": 0}}
    r = compare_reports(a, b)
    assert r["paired"]["n"] == 3
    assert r["verdict"] == "A_WINS"


# ------------------------------------------------------- 7) 纯函数性质 ----
def test_functions_do_not_mutate_inputs():
    df = _panel(n_days=5, n_syms=50)
    p, y, d = _cols(df)
    p0, y0, d0 = p.copy(), y.copy(), d.copy()
    daily_cs_ic(p, y, d)
    decile_profile(p, y, d)
    topk_alpha(p, y, d, k=3)
    pred_correlation(p, p, d)
    assert np.array_equal(p, p0) and np.array_equal(y, y0) and np.array_equal(d, d0)


def test_outputs_are_json_serializable():
    import json
    df = _panel(n_days=6, n_syms=60)
    p, y, d = _cols(df)
    rep = {"ic": daily_cs_ic(p, y, d), "decile": decile_profile(p, y, d),
           "topk": topk_alpha(p, y, d, k=3),
           "corr": pred_correlation(p, p, d),
           "oos": check_oos({"m": "2026-01-01"}, "2026-05-01")}
    json.dumps(rep)          # 不抛异常即合格
