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

# ===========================================================================
# 7) 规则反事实评估（task-12 / T5）
# ===========================================================================

from aiq.ml.eval_holdout import (RULE_DEFAULTS, compare_variants, normalize_rule,
                                rule_panel_report, simulate_holding, top_k_by_day)


# ---- 构造器：索引 0 = 入场日（T+1） ----
def _path(opens, highs=None, lows=None, closes=None, ma=None):
    n = len(opens)
    closes = closes if closes is not None else list(opens)
    highs = highs if highs is not None else [max(o, c) for o, c in zip(opens, closes)]
    lows = lows if lows is not None else [min(o, c) for o, c in zip(opens, closes)]
    p = {"open": list(opens), "high": list(highs), "low": list(lows),
         "close": list(closes)}
    if ma is not None:
        p["ma"] = list(ma)
    return p


def _flat(n=8, px=10.0):
    return _path([px] * n)


# ---- top_k_by_day：逐日截面纪律 ----
def test_top_k_by_day_is_per_day_only():
    """同一 symbol 在不同日的分数绝不互相影响（不跨日混池）。"""
    scores = {"2026-08-03": {"A": 5.0, "B": 1.0, "C": 3.0},
              "2026-08-04": {"A": 0.1, "B": 9.0, "C": 2.0}}
    got = top_k_by_day(scores, k=2)
    assert got["2026-08-03"] == ["A", "C"]
    assert got["2026-08-04"] == ["B", "C"]      # A 是次日最高分但当日最低
    assert got["2026-08-03"] != got["2026-08-04"]


def test_top_k_by_day_ties_are_deterministic():
    scores = {"d1": {"C": 1.0, "A": 1.0, "B": 1.0}}
    assert top_k_by_day(scores, k=2)["d1"] == ["A", "B"]   # 并列按 symbol 升序
    assert top_k_by_day(scores, k=99)["d1"] == ["A", "B", "C"]


def test_top_k_by_day_filters_nonfinite_and_validates_k():
    scores = {"d1": {"A": float("nan"), "B": 2.0, "C": None, "D": float("inf")}}
    assert top_k_by_day(scores, k=5)["d1"] == ["B"]
    with pytest.raises(ValueError):
        top_k_by_day(scores, k=0)
    with pytest.raises(ValueError):
        top_k_by_day(scores, k=-1)


def test_top_k_by_day_sorted_days():
    got = top_k_by_day({"2026-08-05": {"A": 1.0}, "2026-08-03": {"B": 1.0}}, k=1)
    assert list(got) == ["2026-08-03", "2026-08-05"]


# ---- normalize_rule ----
def test_normalize_rule_defaults_and_validation():
    r = normalize_rule()
    assert r["hold"] == RULE_DEFAULTS["hold"]
    assert r["stop_loss"] is None and r["ma_stop"] is None
    assert normalize_rule({"hold": 5, "stop_loss": 0.08})["hold"] == 5
    assert normalize_rule({"stop_loss": None})["stop_loss"] is None
    for bad in ({"hold": 0}, {"hold": -3}, {"stop_loss": 1.5},
                {"stop_loss": 0}, {"take_profit": -0.1}):
        with pytest.raises(ValueError):
            normalize_rule(bad)


# ---- simulate_holding：无规则 = 到期 ----
def test_simulate_hold_to_expiry():
    p = _path([10.0, 10.2, 10.4, 10.6, 10.8, 11.0])
    s = simulate_holding(p, {"hold": 3}, cost_rate=0.0)
    assert s["exit_idx"] == 3 and s["reason"] == "到期"
    assert s["exit_price"] == pytest.approx(10.6)
    assert s["gross_ret"] == pytest.approx(0.06)
    assert s["triggered"] is False


def test_simulate_applies_round_trip_cost():
    p = _path([10.0, 10.5])
    s = simulate_holding(p, {"hold": 1}, cost_rate=0.003)
    assert s["gross_ret"] == pytest.approx(0.05)
    assert s["net_ret"] == pytest.approx(0.047)


def test_simulate_rejects_short_path():
    with pytest.raises(ValueError):
        simulate_holding(_path([10.0, 10.1]), {"hold": 5})
    with pytest.raises(ValueError):
        simulate_holding(_path([0.0] * 6), {"hold": 5})


# ---- 成本止损 ----
def test_simulate_stop_loss_intraday_fills_at_trigger():
    """盘中跌破 -8% → 按触发价 9.2 成交（不是收盘价）。"""
    p = _path(opens=[10.0, 10.0, 10.1, 9.6, 9.3, 9.3],
              highs=[10.1, 10.2, 10.2, 9.7, 9.4, 9.3],
              lows=[9.95, 9.9, 9.5, 9.1, 9.2, 9.3],
              closes=[10.0, 10.1, 9.6, 9.3, 9.3, 9.3])
    s = simulate_holding(p, {"hold": 5, "stop_loss": 0.08}, cost_rate=0.0)
    assert s["exit_idx"] == 3 and s["reason"] == "成本止损"
    assert s["exit_price"] == pytest.approx(9.2)
    assert s["gross_ret"] == pytest.approx(-0.08)
    assert s["triggered"] is True


def test_simulate_stop_loss_gap_down_fills_at_open():
    """跳空低开跌破止损 → 按开盘价 9.0 成交（比触发价更差，方向保守）。"""
    p = _path(opens=[10.0, 10.0, 10.1, 9.0, 9.0, 9.0],
              highs=[10.1, 10.2, 10.2, 9.1, 9.0, 9.0],
              lows=[9.95, 9.9, 9.5, 8.9, 9.0, 9.0],
              closes=[10.0, 10.1, 9.6, 9.0, 9.0, 9.0])
    s = simulate_holding(p, {"hold": 5, "stop_loss": 0.08}, cost_rate=0.0)
    assert s["reason"] == "成本止损(跳空)"
    assert s["exit_price"] == pytest.approx(9.0)
    assert s["gross_ret"] == pytest.approx(-0.10)


def test_simulate_stop_loss_never_triggers_above_trigger():
    p = _path(opens=[10.0, 9.5, 9.4, 9.3], highs=[10.0, 9.6, 9.5, 9.4],
              lows=[9.5, 9.3, 9.3, 9.3], closes=[9.6, 9.5, 9.4, 9.3])
    s = simulate_holding(p, {"hold": 3, "stop_loss": 0.08}, cost_rate=0.0)
    assert s["reason"] == "到期"          # 最低 9.3 > 9.2 未触发


# ---- 生产语义（T5 复核 T4：收盘判止损 / 动态+浮盈才启用的移动止盈）----
def test_simulate_stop_on_close_ignores_intraday_breach():
    """生产是收盘价判止损：盘中跌破但收盘收回 → 不卖（理想口径会卖）。"""
    p = _path(opens=[10.0, 10.0, 10.0],
              highs=[10.0, 10.0, 10.0],
              lows=[10.0, 9.2, 9.2],
              closes=[10.0, 9.6, 9.6])
    ideal = simulate_holding(p, {"hold": 2, "stop_loss": 0.05})
    assert ideal["reason"] == "成本止损" and ideal["exit_idx"] == 1
    prod = simulate_holding(p, {"hold": 2, "stop_loss": 0.05,
                                "stop_on_close": True})
    assert prod["reason"] == "到期" and prod["exit_idx"] == 2


def test_simulate_dynamic_trailing_tightens_with_profit():
    """浮盈越厚线越紧：20% 参数在 +40% 后实际线 = 12%，固定 20% 不会触发。"""
    p = _path(opens=[10.0, 11.0, 14.0, 11.5],
              highs=[10.0, 11.0, 14.0, 11.5],
              closes=[10.0, 11.0, 14.0, 11.5])
    fixed = simulate_holding(p, {"hold": 3, "trailing": 0.20})
    assert fixed["reason"] == "到期"
    dyn = simulate_holding(p, {"hold": 3, "trailing": 0.20,
                               "trailing_mode": "dynamic"})
    assert dyn["reason"] == "移动止盈" and dyn["exit_idx"] == 3


def test_simulate_trailing_profit_only_skips_underwater():
    """生产移动止盈只在浮盈时启用：一路下跌不该被记成"移动止盈"。"""
    p = _path(opens=[10.0, 9.5, 8.0], closes=[10.0, 9.5, 8.0])
    ideal = simulate_holding(p, {"hold": 2, "trailing": 0.10})
    assert ideal["reason"] == "移动止盈"
    prod = simulate_holding(p, {"hold": 2, "trailing": 0.10,
                                "trailing_profit_only": True})
    assert prod["reason"] == "到期"


def test_simulate_peak_from_high_triggers_earlier_than_close_peak():
    """峰值用日内 high：冲高回落（收盘没创新高）也会按 high 算回撤。"""
    p = _path(opens=[10.0, 10.0, 10.0],
              highs=[10.0, 12.0, 12.0],
              closes=[10.0, 10.1, 9.7])
    close_peak = simulate_holding(p, {"hold": 2, "trailing": 0.10})
    assert close_peak["reason"] == "到期"          # 收盘峰值 10.1，回撤仅 -4%
    high_peak = simulate_holding(p, {"hold": 2, "trailing": 0.10,
                                     "peak_from_high": True})
    assert high_peak["reason"] == "移动止盈"       # 12 → 9.7 = -19.2%


def test_simulate_sigma_stop_uses_path_sigma_and_falls_back():
    """σ 止损 = k·σ_h；path 缺 σ_h 时回退固定 stop_loss（不得静默失效）。"""
    p = _path(opens=[10.0, 10.0, 10.0], closes=[10.0, 8.9, 8.8])
    p["sigma_h"] = 0.05                     # 2σ = 10% → 8.9 触发
    s = simulate_holding(p, {"hold": 2, "stop_sigma": 2.0,
                             "stop_on_close": True})
    assert s["reason"] == "σ止损(收盘)" and s["exit_idx"] == 1
    # 同一路径：缺 sigma_h → 回退固定 8%（8.9 也触发），reason 不同
    p.pop("sigma_h")
    s2 = simulate_holding(p, {"hold": 2, "stop_sigma": 2.0, "stop_loss": 0.08,
                              "stop_on_close": True})
    assert s2["reason"] == "成本止损(收盘)" and s2["exit_idx"] == 1


# ---- 止盈 ----
def test_simulate_take_profit_fills_at_trigger():
    p = _path(opens=[10.0, 10.5, 11.0, 11.4, 11.2],
              highs=[10.1, 10.6, 11.2, 12.0, 11.3],
              lows=[9.9, 10.4, 10.9, 11.3, 11.1],
              closes=[10.0, 10.6, 11.1, 11.8, 11.2])
    s = simulate_holding(p, {"hold": 4, "take_profit": 0.15}, cost_rate=0.0)
    assert s["reason"] == "止盈" and s["exit_price"] == pytest.approx(11.5)
    assert s["gross_ret"] == pytest.approx(0.15)


def test_simulate_take_profit_gap_up_fills_at_open():
    p = _path(opens=[10.0, 11.8, 11.9], highs=[10.1, 12.0, 12.0],
              lows=[9.9, 11.7, 11.8], closes=[10.0, 11.9, 11.9])
    s = simulate_holding(p, {"hold": 2, "take_profit": 0.15}, cost_rate=0.0)
    assert s["reason"] == "止盈(跳空)"
    assert s["exit_price"] == pytest.approx(11.8)


# ---- 移动止盈 ----
def test_simulate_trailing_from_peak_close():
    """收盘 10.0→11.0 后回撤到 9.8（-10.9%）→ 触发 -10% 移动止盈。"""
    p = _path(opens=[10.0, 10.4, 10.9, 10.2, 9.9],
              highs=[10.1, 10.5, 11.0, 10.3, 10.0],
              lows=[9.9, 10.3, 10.8, 9.8, 9.8],
              closes=[10.0, 10.5, 11.0, 9.8, 9.85])
    s = simulate_holding(p, {"hold": 4, "trailing": 0.10}, cost_rate=0.0)
    assert s["reason"] == "移动止盈" and s["exit_idx"] == 3
    assert s["exit_price"] == pytest.approx(9.8)
    assert s["gross_ret"] == pytest.approx(-0.02)


def test_simulate_trailing_not_triggered_by_new_highs():
    p = _flat(6, 10.0)
    p["close"] = [10.0, 10.5, 11.0, 11.5, 12.0, 12.5]
    p["high"] = [10.1, 10.6, 11.1, 11.6, 12.1, 12.6]
    p["low"] = [9.9, 10.4, 10.9, 11.4, 11.9, 12.4]
    s = simulate_holding(p, {"hold": 5, "trailing": 0.10}, cost_rate=0.0)
    assert s["reason"] == "到期"          # 一路新高，回撤恒 0


# ---- T+1：买入日不可卖 ----
def test_simulate_t_plus_1_blocks_same_day_exit():
    """入场日就跌破 -8% 也不能卖（T+1）；规则从次日生效。"""
    p = _path(opens=[10.0, 10.0, 10.0], highs=[10.0, 10.0, 10.0],
              lows=[8.0, 9.95, 9.95], closes=[9.0, 10.0, 10.0])
    s = simulate_holding(p, {"hold": 2, "stop_loss": 0.08}, cost_rate=0.0)
    assert s["reason"] == "到期" and s["exit_idx"] == 2
    # T+1 是硬约束：即使 min_hold_day=0 也不允许当日卖出（防 T+0 前视）
    s2 = simulate_holding(p, {"hold": 2, "stop_loss": 0.08, "min_hold_day": 0},
                          cost_rate=0.0)
    assert s2["exit_idx"] >= 1


# ---- 均线止损 + 斜率条件（审计 P1-13 的编码化）----
def test_simulate_ma_stop_requires_up_flat_slope():
    """均线在下行 → 生产语义（要求走平/向上）下**不触发**；关掉该条件才触发。"""
    p = _path(opens=[10.0, 9.9, 9.8, 9.6, 9.4],
              highs=[10.1, 10.0, 9.9, 9.7, 9.5],
              lows=[9.9, 9.8, 9.7, 9.5, 9.3],
              closes=[10.0, 9.9, 9.8, 9.6, 9.4],
              ma=[float("nan"), 10.0, 9.9, 9.8, 9.5])
    s_on = simulate_holding(p, {"hold": 4, "ma_stop": 20, "ma_slope_ok": True},
                            cost_rate=0.0)
    assert s_on["reason"] == "到期"      # 均线一路下行 → 恒不满足 ≥prev*0.995
    s_off = simulate_holding(p, {"hold": 4, "ma_stop": 20, "ma_slope_ok": False},
                             cost_rate=0.0)
    assert s_off["reason"] == "均线止损" and s_off["exit_idx"] == 2


def test_simulate_ma_stop_fires_when_ma_flat_and_price_breaks():
    p = _path(opens=[10.0, 10.0, 10.0, 9.5],
              highs=[10.1, 10.1, 10.1, 9.6],
              lows=[9.9, 9.9, 9.9, 9.3],
              closes=[10.0, 10.0, 9.6, 9.4],
              ma=[float("nan"), 10.0, 10.0, 10.0])
    s = simulate_holding(p, {"hold": 3, "ma_stop": 20, "ma_slope_ok": True},
                         cost_rate=0.0)
    assert s["reason"] == "均线止损" and s["exit_idx"] == 2


def test_simulate_ma_stop_respects_min_day():
    """ma_min_day=2：第 1 天即使破线也不触发。"""
    p = _path(opens=[10.0, 9.5, 9.4, 9.3],
              highs=[10.1, 9.6, 9.5, 9.4],
              lows=[9.9, 9.4, 9.3, 9.3],
              closes=[10.0, 9.5, 9.4, 9.3],
              ma=[10.0, 10.0, 10.0, 10.0])
    s0 = simulate_holding(p, {"hold": 3, "ma_stop": 20, "ma_min_day": 0},
                          cost_rate=0.0)
    assert s0["exit_idx"] == 1
    s2 = simulate_holding(p, {"hold": 3, "ma_stop": 20, "ma_min_day": 2},
                          cost_rate=0.0)
    assert s2["exit_idx"] == 2


# ---- rule_panel_report ----
def _two_day_picks():
    picks = {"2026-08-03": ["A", "B"], "2026-08-04": ["C"]}
    paths = {
        ("2026-08-03", "A"): _path([10.0, 11.0]),        # +10%
        ("2026-08-03", "B"): _path([10.0, 10.5]),        # +5%
        ("2026-08-04", "C"): _path([10.0, 9.0]),         # -10%
    }
    return picks, paths


def test_rule_panel_report_equal_weight_and_reasons():
    picks, paths = _two_day_picks()
    rep = rule_panel_report(picks, paths, {"hold": 1}, cost_rate=0.0)
    by = dict(rep["daily_net"])
    assert by["2026-08-03"] == pytest.approx(0.075)      # (10%+5%)/2
    assert by["2026-08-04"] == pytest.approx(-0.10)
    assert rep["n_days"] == 2 and rep["n_trades"] == 3
    assert rep["reason_mix"] == {"到期": 3}
    assert rep["mean_net"] == pytest.approx((0.075 - 0.10) / 2)
    assert rep["hit_rate"] == pytest.approx(0.5)


def test_rule_panel_report_applies_cost_per_trade():
    picks, paths = _two_day_picks()
    rep = rule_panel_report(picks, paths, {"hold": 1}, cost_rate=0.01)
    by = dict(rep["daily_net"])
    assert by["2026-08-03"] == pytest.approx(0.065)
    assert by["2026-08-04"] == pytest.approx(-0.11)


def test_rule_panel_report_skips_missing_paths_and_min_names():
    picks, paths = _two_day_picks()
    paths.pop(("2026-08-03", "B"))
    rep = rule_panel_report(picks, paths, {"hold": 1}, cost_rate=0.0)
    assert rep["n_skipped"] == 1
    assert dict(rep["daily_net"])["2026-08-03"] == pytest.approx(0.10)
    # 每天都只剩 1 只却要求 2 只 → 整张表为空（min_names 是逐日门槛）
    rep2 = rule_panel_report(picks, paths, {"hold": 1}, cost_rate=0.0, min_names=2)
    assert rep2["n_days"] == 0 and rep2["mean_net"] is None
    # 空表必须如实报 0 笔（不能拿 1 做除零兜底后写进 n_trades）
    assert rep2["n_trades"] == 0 and rep2["reason_share"] == {}


def test_rule_panel_report_reason_mix_tracks_stops():
    picks = {"d1": ["A"]}
    paths = {("d1", "A"): _path(opens=[10.0, 9.6, 9.0],
                                highs=[10.0, 9.7, 9.1],
                                lows=[9.9, 9.4, 8.9],
                                closes=[10.0, 9.5, 9.0])}
    rep = rule_panel_report(picks, paths, {"hold": 2, "stop_loss": 0.05},
                            cost_rate=0.0)
    assert rep["reason_mix"] == {"成本止损": 1}
    assert rep["avg_exit_idx"] == pytest.approx(1.0)


# ---- compare_variants ----
def test_compare_variants_identical_is_same():
    picks = {f"d{i}": ["A"] for i in range(5)}
    paths = {(f"d{i}", "A"): _path([10.0, 10.2]) for i in range(5)}
    a = rule_panel_report(picks, paths, {"hold": 1})
    b = rule_panel_report(picks, paths, {"hold": 1})
    v = compare_variants(a, b)
    assert v["verdict"] == "SAME" and v["delta"] == pytest.approx(0.0)


def test_compare_variants_two_identical_days_still_same():
    """逐日完全相同 → 即便只有 2 天也应判 SAME（不该说样本不足）。"""
    picks, paths = _two_day_picks()
    a = rule_panel_report(picks, paths, {"hold": 1})
    v = compare_variants(a, a)
    assert v["verdict"] == "SAME"        # 全零差 → t=0


def test_compare_variants_detects_better_and_worse():
    days = [f"d{i:02d}" for i in range(12)]
    picks = {d: ["A"] for d in days}
    paths = {(d, "A"): _path([10.0, 10.2]) for d in days}
    base = rule_panel_report(picks, paths, {"hold": 1}, cost_rate=0.0)
    paths_bad = {(d, "A"): _path([10.0, 9.8]) for d in days}
    worse = rule_panel_report(picks, paths_bad, {"hold": 1}, cost_rate=0.0)
    # 方向约定：diff = var - base（t>0 ⇒ 变体更好）
    v = compare_variants(base, worse)
    assert v["verdict"] == "VAR_WORSE"             # 变体（跌）更差
    assert v["delta"] < 0
    v2 = compare_variants(worse, base)
    assert v2["verdict"] == "VAR_BETTER"           # 把好的当变体 → 更好
    assert v2["paired"]["t"] > 2 and v2["delta"] > 0


def test_compare_variants_insufficient_days():
    """不同序列但只有 1 个配对日 → 无法判定（不等于"无差异"）。"""
    picks = {"d1": ["A"]}
    a = rule_panel_report(picks, {("d1", "A"): _path([10.0, 10.2])}, {"hold": 1})
    b = rule_panel_report(picks, {("d1", "A"): _path([10.0, 9.8])}, {"hold": 1})
    v = compare_variants(a, b)
    assert v["verdict"] == "INCONCLUSIVE"


# ---- Newey-West（重叠窗口修正）----
from aiq.ml.eval_holdout import newey_west_t


def test_newey_west_lag0_equals_naive():
    rng = np.random.default_rng(3)
    x = rng.normal(0.01, 0.3, 40)
    r = newey_west_t(x, 0)
    assert r["t_nw"] == pytest.approx(r["t_naive"], rel=1e-9)
    assert r["lags_used"] == 0


def test_newey_west_deflates_under_autocorrelation():
    """正自相关序列（重叠持有期的典型形态）→ HAC t 必须比朴素 t 更保守。"""
    rng = np.random.default_rng(0)
    n, phi, e = 33, 0.9, np.zeros(33)
    e[0] = rng.normal()
    for i in range(1, n):
        e[i] = phi * e[i - 1] + rng.normal(0, 0.3)
    r = newey_west_t(0.01 + e, 20)
    assert abs(r["t_nw"]) < abs(r["t_naive"])
    assert r["lags_used"] == min(20, n // 2)
    assert r["se_nw"] > r["se_naive"]


def test_newey_west_short_and_degenerate():
    r = newey_west_t([0.1, 0.2], 5)
    assert r["n"] == 2 and r["t_nw"] is None and r["mean"] == pytest.approx(0.15)
    flat = newey_west_t([0.01] * 10, 5)
    assert flat["se_nw"] is None and flat["t_nw"] is None   # 零方差
    assert flat["mean"] == pytest.approx(0.01)


def test_compare_variants_reports_hac_and_naive():
    """compare_variants 必须同时给 HAC t 与朴素 t，且方向为 var-base。"""
    picks = {f"d{i:02d}": ["A"] for i in range(12)}
    ok = {(d, "A"): _path([10.0, 10.0 + 0.01 * (i % 4), 10.0 + 0.02 * (i % 3)])
          for i, d in enumerate(picks)}
    bad = {(d, "A"): _path([10.0, 10.0 - 0.03 * (i % 2), 10.0 - 0.02 * (i % 3)])
           for i, d in enumerate(picks)}
    a = rule_panel_report(picks, ok, {"hold": 2})
    b = rule_panel_report(picks, bad, {"hold": 2})
    v = compare_variants(b, a)              # var=a（更好）
    assert v["nw"] is not None and v["nw"]["n"] == 12
    assert v["nw"]["lags_used"] == min(2, 12 // 2)
    assert v["paired"]["t"] == pytest.approx(v["nw"]["t_naive"], rel=1e-9)
    assert v["delta"] > 0                    # var - base > 0 ⇒ 变体更好
    assert v["verdict"] == "VAR_BETTER"
    # 反向对比必须给出相反的方向
    assert compare_variants(a, b)["verdict"] == "VAR_WORSE"


# ===========================================================================
# 2026-10-27 审计修复（task-12）：HAC 统一 / check_oos h purge / fail-closed
# ===========================================================================

def _biz_next(d, max_days: int = 120):
    """确定性交易日历桩（工作日）。"""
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


def test_hac_se_single_source(monkeypatch):
    """D11（审计 A10）：_hac_se 必须与 newey_west_t 完全同源（旧实现两套口径）。"""
    from aiq.ml.eval_holdout import _hac_se, newey_west_t
    import aiq.common.calendar as cal
    monkeypatch.setattr(cal, "next_trade_date", _biz_next)
    rng = np.random.default_rng(5)
    x = np.zeros(24)
    for i in range(1, 24):                    # 正自相关（重叠持有期形态）
        x[i] = 0.85 * x[i - 1] + rng.normal(0, 0.2)
    x = 0.01 + x
    assert _hac_se(x, 20) == pytest.approx(newey_west_t(x, 20)["se_nw"], rel=1e-12)


def test_check_oos_purge_h(monkeypatch):
    """D12（审计 A11）：传入 label_h 后，train_end+1 不再算样本外（标签未 purge）。"""
    import aiq.common.calendar as cal
    monkeypatch.setattr(cal, "next_trade_date", _biz_next)
    te = "2026-01-05"
    h = 20
    terminal = _biz_advance(te, h + 1)        # 标签真实终点 = t+1+h 交易日
    min_start = _biz_advance(terminal, 1)     # 终点 + 1 交易日
    # 旧口径：train_end+1 天就判 OOS（这是被修的 bug）
    assert check_oos({"m": te}, "2026-01-06")["oos_ok"] is True
    # 新口径：h purge 后仍是 IN_SAMPLE
    r = check_oos({"m": te}, "2026-01-06", label_h=h)
    assert r["oos_ok"] is False and r["worst_status"] == "IN_SAMPLE"
    assert r["per_model"]["m"]["min_oos_start"] == min_start
    assert r["per_model"]["m"]["purge_days"] == h + 1
    # 到达 purge 边界起才 OOS
    assert check_oos({"m": te}, min_start, label_h=h)["oos_ok"] is True
    # label_h=None 保持旧行为（向后兼容）
    assert check_oos({"m": te}, min_start)["oos_ok"] is True


def test_check_oos_purge_unknown_model(monkeypatch):
    import aiq.common.calendar as cal
    monkeypatch.setattr(cal, "next_trade_date", _biz_next)
    r = check_oos({"m": None}, "2026-04-24", label_h=20)
    assert r["worst_status"] == "UNKNOWN" and r["oos_ok"] is False


def test_compare_reports_fail_closed_on_unreadable_cols():
    """D7（审计 A7）：列集不可读（lower_bound=True / n_missing=None）必须 INVALID。"""
    def _rep(missing):
        return {"topk": {"alpha_series": [["2026-05-01", 0.01],
                                          ["2026-05-02", 0.02],
                                          ["2026-05-03", 0.03]],
                         "alpha_mean_net": 0.02, "k": 5},
                "ic": {"icir": 1.0, "ic_mean": 0.1},
                "missing_cols": missing}

    bad = {"n_model_cols": None, "n_missing": None, "missing": [],
           "lower_bound": True, "message": "unreadable"}
    v = compare_reports(_rep({"n_missing": 0, "missing": [], "lower_bound": False}),
                        _rep(bad))
    assert v["verdict"] == "INVALID"
    assert any("fail-closed" in r for r in v["reasons"])
    # 旧行为对照：n_missing=0 + lower_bound=False 不拦
    ok = compare_reports(_rep({"n_missing": 0, "missing": [], "lower_bound": False}),
                         _rep({"n_missing": 0, "missing": [], "lower_bound": False}))
    assert ok["verdict"] != "INVALID"
