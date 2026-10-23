# -*- coding: utf-8 -*-
"""T3 元标签（meta-labeling）回归测试。

覆盖（全部离线、无 DB、无重训练）：
- 前向净收益口径与 as-of 纪律（d+1 开盘入场 / d+1+h 收盘出场 / 扣成本 / 污染防护）；
- 元标签两种口径（beat_benchmark / topk）与按 (date, profile) 分组；
- as-of 特征（未来 bar 不影响决策日特征；估值只用 ≤ 决策日的最近一条）；
- **按决策日分组 + purge 的扩窗切分**（切分错了指标会虚高，这是本任务最重要的不变量）；
- 配对评估（净成本 top-K alpha 的配对 t，而不是 AUC）；
- 端到端走前评估：有真实信号时能检出（Δ>0、p<0.05），无信号时不虚构（p 大）；
- 组合接口与一级初筛一致。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aiq.ml.meta_label import (CONTEXT_FEATURES, DEFAULT_COST_RATE, MetaConfig,
                               add_market_context, add_valuation_features,
                               build_bar_features, build_candidate_table,
                               combine_meta_with_primary, evaluate_walk_forward,
                               expanding_group_folds, fit_meta_model,
                               forward_net_returns, group_alpha, make_meta_labels,
                               paired_compare, predict_meta, select_top_k)


# ---------------------------------------------------------------- 造数工具

def _bars(opens, closes, start="2025-01-02", symbol="600001") -> dict[str, pd.DataFrame]:
    dates = pd.bdate_range(start, periods=len(closes))
    return {symbol: pd.DataFrame({
        "symbol": symbol, "trade_date": dates,
        "open": np.asarray(opens, dtype=float),
        "close": np.asarray(closes, dtype=float),
        "amount": np.linspace(1e6, 2e6, len(closes)),
    })}


def _synthetic_dataset(n_days: int = 20, n_symbols: int = 40, *, signal: bool,
                       seed: int = 0) -> pd.DataFrame:
    """构造 (date, profile, symbol) 级候选表：signal=True 时 mom20 真实决定收益。"""
    rng = np.random.default_rng(seed)
    rows = []
    dates = pd.bdate_range("2025-01-02", periods=n_days).strftime("%Y-%m-%d")
    for d in dates:
        mom = rng.normal(0, 1, n_symbols)
        noise = rng.normal(0, 0.1, n_symbols)
        ret_gross = (0.10 * mom + noise) if signal else noise
        ret_net = ret_gross - DEFAULT_COST_RATE
        score = rng.uniform(0, 1, n_symbols)      # 一级分与收益无关（纯噪声排序）
        bench = float(np.median(ret_net))
        univ_mean = float(np.mean(ret_net))
        order = np.argsort(-score)
        rank_pct = pd.Series(score).rank(pct=True).to_numpy()
        for i in range(n_symbols):
            rows.append({
                "date": d, "profile": "main", "symbol": f"600{i:03d}",
                "score": float(score[i]), "ret_net": float(ret_net[i]),
                "ret_gross": float(ret_gross[i]), "bench_net": bench,
                "univ_net_mean": univ_mean,
                "pool_rank_pct": float(rank_pct[i]),
                "pool_rank_topk": float(order.tolist().index(i) + 1),
                "score_gap_cut": float(score[i] - score[order[min(4, n_symbols - 1)]]),
                "score_std_pool": float(np.std(score)),
                "vol20": float(abs(rng.normal(0.02, 0.01))),
                "mom5": float(rng.normal(0, 0.05)),
                "mom20": float(mom[i]),
                "dist_high20": float(-abs(rng.normal(0.02, 0.02))),
                "log_amount20": float(rng.normal(15, 1)),
                "turnover20": float(abs(rng.normal(0.02, 0.01))),
                "log_market_cap": float(rng.normal(22, 1)),
                "mkt_breadth": 0.5, "mkt_mom20": 0.0,
                "industry_code": float(i % 7), "profile_code": 0.0,
                "y_meta": int(ret_net[i] > bench),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 前向净收益

def test_forward_net_return_convention_and_cost():
    """d 收盘信号 → d+1 开盘入场 → d+1+h 收盘出场，扣 cost_rate。"""
    closes = [10.0, 11.0, 12.0, 13.0, 14.0]
    opens = [10.0, 10.5, 11.5, 12.5, 13.5]
    bars = _bars(opens, closes)
    dates = sorted(bars["600001"]["trade_date"].dt.strftime("%Y-%m-%d"))
    out = forward_net_returns(bars, [dates[0]], h=2, cost_rate=0.001)
    assert len(out) == 1
    # entry=open[d1]=10.5, exit=close[d+1+2]=close[d3]=13.0
    expected = 13.0 / 10.5 - 1.0 - 0.001
    assert out["ret_net"].iloc[0] == pytest.approx(expected)
    assert out["ret_gross"].iloc[0] == pytest.approx(13.0 / 10.5 - 1.0)


def test_forward_net_return_requires_full_window():
    """窗口不完整（未来 bar 不存在）→ 该决策日不出现在结果里（不是 0，而是 NaN 语义）。"""
    closes = [10.0, 11.0, 12.0, 13.0]
    bars = _bars([10.0, 10.5, 11.5, 12.5], closes)
    dates = sorted(bars["600001"]["trade_date"].dt.strftime("%Y-%m-%d"))
    out = forward_net_returns(bars, dates, h=2)
    # 只有第一个决策日窗口完整（d0 → 入场 d1 → 出场 d1+2=d3）
    assert list(out["date"]) == [dates[0]]
    # h 必须 ≥1
    with pytest.raises(ValueError):
        forward_net_returns(bars, dates, h=0)


def test_forward_net_return_guards_pollution_and_gap():
    """单窗口 |ret|>100% 或入场日跳空>21% 视为污染 → 剔除。"""
    # 跳空 30%（除权/污染）
    bars = _bars([10.0, 13.0, 13.2], [10.0, 13.0, 13.2])
    dates = sorted(bars["600001"]["trade_date"].dt.strftime("%Y-%m-%d"))
    assert forward_net_returns(bars, [dates[0]], h=1).empty
    # 收益 150%
    bars = _bars([10.0, 10.0, 25.0], [10.0, 10.0, 25.0])
    assert forward_net_returns(bars, [dates[0]], h=1).empty


# ---------------------------------------------------------------- 元标签

def test_meta_label_beat_benchmark_per_group():
    df = pd.DataFrame({
        "date": ["d1"] * 4 + ["d1"] * 4,
        "profile": ["main"] * 4 + ["star"] * 4,
        "ret_net": [-0.02, -0.01, 0.01, 0.02, 0.05, 0.06, 0.07, 0.08],
        "bench_net": [0.0] * 8,
    })
    out = make_meta_labels(df, label_mode="beat_benchmark")
    assert out["y_meta"].tolist() == [0, 0, 1, 1, 1, 1, 1, 1]
    # 分组：star 组用自己的 median（0.065）作基准
    out2 = make_meta_labels(df.assign(bench_net=[0.0] * 4 + [0.065] * 4),
                            label_mode="beat_benchmark")
    assert out2["y_meta"].tolist()[-4:] == [0, 0, 1, 1]


def test_meta_label_topk_and_small_group():
    df = pd.DataFrame({
        "date": ["d1"] * 6,
        "profile": ["main"] * 6,
        "ret_net": [0.05, 0.04, 0.03, 0.02, 0.01, -0.01],
        "bench_net": [0.0] * 6,
    })
    out = make_meta_labels(df, k=2, label_mode="topk")
    assert out["y_meta"].tolist() == [1, 1, 0, 0, 0, 0]
    # 组内样本 < k → 全 0（并标记不可用）
    small = make_meta_labels(df.head(2), k=5, label_mode="topk")
    assert small["y_meta"].tolist() == [0, 0]
    with pytest.raises(ValueError):
        make_meta_labels(df, label_mode="nope")
    # NaN 前向收益 → y_meta NaN
    df2 = df.copy()
    df2.loc[0, "ret_net"] = np.nan
    assert np.isnan(make_meta_labels(df2, label_mode="beat_benchmark")["y_meta"].iloc[0])


# ---------------------------------------------------------------- as-of 特征

def test_bar_features_asof_ignores_future_bars():
    """在决策日之后插入暴涨/暴跌 bar，决策日的 as-of 特征必须逐值不变。"""
    rng = np.random.default_rng(3)
    closes = 10 * np.cumprod(1 + rng.normal(0, 0.01, 60))
    bars = _bars(closes * 0.999, closes)
    d = str(bars["600001"]["trade_date"].iloc[40].date())
    f1 = build_bar_features(bars).set_index("date")
    # 决策日之后的价格整体翻倍（未来数据）
    b2 = bars["600001"].copy()
    b2.loc[b2.index > 40, "close"] *= 2.0
    b2.loc[b2.index > 40, "open"] *= 2.0
    f2 = build_bar_features({"600001": b2}).set_index("date")
    cols = ["vol20", "mom5", "mom20", "dist_high20", "amount20"]
    np.testing.assert_allclose(f1.loc[d, cols].to_numpy(dtype=float),
                               f2.loc[d, cols].to_numpy(dtype=float))


def test_bar_features_values():
    closes = np.array([10, 11, 10, 12, 11, 13, 12, 14, 13, 15, 14, 16,
                       15, 17, 16, 18, 17, 19, 18, 20, 19], dtype=float)
    bars = _bars(closes, closes)
    f = build_bar_features(bars, industry_map={"600001": "电子"})
    last = f.iloc[-1]
    assert last["industry"] == "电子"
    assert last["mom5"] == pytest.approx(closes[-1] / closes[-6] - 1)
    assert last["mom20"] == pytest.approx(closes[-1] / closes[-21] - 1)
    assert last["dist_high20"] <= 0
    assert last["vol20"] > 0
    assert last["amount20"] == pytest.approx(f["amount20"].iloc[-1])


def test_market_context_uses_only_same_day():
    feats = pd.DataFrame({
        "date": ["d1"] * 3 + ["d2"] * 3,
        "ret1": [0.01, -0.02, 0.03, -0.01, -0.02, 0.0],
        "mom20": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    })
    out = add_market_context(feats)
    assert out.loc[0, "mkt_breadth"] == pytest.approx(2 / 3)
    assert out.loc[3, "mkt_breadth"] == pytest.approx(0.0)
    assert out.loc[3, "mkt_mom20"] == pytest.approx(0.5)


def test_valuation_features_asof_forward_fill_only():
    """估值只取 ≤ 决策日的最近一条；决策日之后的估值不得泄漏进来。"""
    cand = pd.DataFrame({
        "symbol": ["600001"] * 3,
        "date": ["2025-01-10", "2025-01-10", "2025-01-10"],
        "amount20": [1e6, 1e6, 1e6],
    })
    cand.loc[1, "symbol"] = "600002"
    cand.loc[2, "symbol"] = "600003"
    valuation = pd.DataFrame({
        "symbol": ["600001", "600001", "600002", "600003"],
        "trade_date": ["2025-01-08", "2025-01-20", "2025-01-09", "2025-01-20"],
        "turnover_rate": [1.0, 9.0, 2.0, 9.0],
        "market_cap": [1e9, 9e9, 2e9, 9e9],
    })
    out = add_valuation_features(cand, valuation).set_index("symbol")
    assert out.loc["600001", "market_cap_v"] == pytest.approx(1e9)   # 用 01-08，不用 01-20
    assert out.loc["600002", "market_cap_v"] == pytest.approx(2e9)
    assert np.isnan(out.loc["600003", "market_cap_v"])                # 只有未来值 → NaN
    assert out.loc["600001", "turnover20"] == pytest.approx(1e6 / 1e9)


# ---------------------------------------------------------------- 切分纪律

def test_expanding_group_folds_purge_discipline():
    dates = [f"2025-01-{i:02d}" for i in range(1, 23)]   # 22 个决策日
    folds = expanding_group_folds(dates, h=5, min_train_days=3)
    assert folds, "22 天 h=5 应有合法折"
    pos = {d: i for i, d in enumerate(dates)}
    for train, test in folds:
        assert max(pos[d] for d in train) <= pos[test] - 5 - 1, \
            "训练日标签窗口必须整体早于测试日（purge=h）"
        assert all(pos[d] < pos[test] for d in train)
    # 扩窗：训练集单调变大
    sizes = [len(t) for t, _ in folds]
    assert sizes == sorted(sizes)
    # 决策日不足 → 诚实返回空列表（h=20 只有 22 天时无法切分）
    assert expanding_group_folds(dates, h=20, min_train_days=10) == []
    # min_train_days 门槛
    assert all(len(t) >= 3 for t, _ in folds)


def test_folds_respect_extra_purge():
    dates = [f"d{i:02d}" for i in range(30)]
    folds = expanding_group_folds(dates, h=2, min_train_days=2, purge=6)
    pos = {d: i for i, d in enumerate(dates)}
    for train, test in folds:
        assert max(pos[d] for d in train) <= pos[test] - 6 - 1


# ---------------------------------------------------------------- 选择/评估原语

def test_select_top_k_deterministic_ties():
    pool = pd.DataFrame({
        "symbol": ["a", "b", "c", "d"],
        "score": [0.9, 0.8, 0.8, 0.7],
        "prob": [0.5, 0.7, 0.7, 0.9],
    })
    sel = select_top_k(pool, 2, score_col="prob")
    assert list(sel["symbol"]) == ["d", "b"]      # prob 降序，平局按 score 降序
    sel2 = select_top_k(pool, 2, score_col="prob")
    assert list(sel2["symbol"]) == list(sel["symbol"])   # 可复现


def test_group_alpha_net_cost_and_hit_rate():
    selected = pd.DataFrame({"ret_net": [0.05, -0.01], "ret_gross": [0.053, -0.007]})
    out = group_alpha(selected, universe_net_mean=0.01,
                      cost_rate=DEFAULT_COST_RATE)
    assert out["n"] == 2
    assert out["alpha_net"] == pytest.approx((0.05 - 0.01 + (-0.01 - 0.01)) / 2)
    assert out["alpha_gross"] == pytest.approx((0.053 + (-0.007)) / 2 - 0.01)
    assert out["hit_rate"] == pytest.approx(0.5)


def test_paired_compare_detects_and_rejects():
    rng = np.random.default_rng(0)
    days = 30
    base = rng.normal(0.01, 0.005, days)
    good = base + 0.02
    res = paired_compare(pd.Series(base), pd.Series(good))
    assert res["delta"] == pytest.approx(0.02)
    assert res["t"] > 5 and res["p"] < 1e-4
    # 无差异 → 不能拒绝原假设（p>0.05 即"未检出差异"，不必强求 p>0.2）
    same = paired_compare(pd.Series(base), pd.Series(base + rng.normal(0, 0.001, days)))
    assert same["p"] > 0.05
    # NaN 对齐
    meta = pd.Series(good)
    meta.iloc[:5] = np.nan
    assert paired_compare(pd.Series(base), meta)["n"] == days - 5


# ---------------------------------------------------------------- 端到端走前评估

def test_walk_forward_detects_real_signal_and_random_control():
    """有真实信号（mom20 → 收益）时：二级模型应显著提升净 alpha，随机对照不行。"""
    ds = _synthetic_dataset(n_days=20, n_symbols=40, signal=True)
    cfg = MetaConfig(h=2, k=3, min_train_days=5, n_estimators=40,
                     learning_rate=0.1, num_leaves=3, min_child_samples=20,
                     early_stopping_rounds=10)
    res = evaluate_walk_forward(ds, cfg, k_by_profile={"main": 3}, random_trials=5)
    assert res["folds"] > 5 and res["n_groups"] > 5
    meta, rnd = res["meta"], res["random"]
    assert meta["delta"] > 0.05 and meta["p"] < 0.01, f"应有显著增益: {meta}"
    # 随机对照没有增益（且明显低于二级）
    assert rnd["delta"] < meta["delta"] / 2
    # 元模型 AUC 应明显 > 0.5（诊断项，不是结论）
    assert res["auc_mean"] is not None and res["auc_mean"] > 0.6


def test_walk_forward_no_signal_does_not_fabricate_alpha():
    """无信号（收益与特征独立）时：不能得出"二级模型有用"的结论。"""
    ds = _synthetic_dataset(n_days=20, n_symbols=40, signal=False, seed=7)
    cfg = MetaConfig(h=2, k=3, min_train_days=5, n_estimators=40,
                     learning_rate=0.1, num_leaves=3, min_child_samples=20,
                     early_stopping_rounds=10)
    res = evaluate_walk_forward(ds, cfg, k_by_profile={"main": 3}, random_trials=5)
    assert res["folds"] > 0
    meta = res["meta"]
    assert not (meta["delta"] > 0 and meta["p"] < 0.05), \
        f"无信号时不应报显著增益: {meta}"


def test_walk_forward_returns_empty_when_no_honest_fold():
    """h=20 + 22 个决策日 → 0 折（这是数据约束，不是 bug，绝不硬凑重叠切分）。"""
    ds = _synthetic_dataset(n_days=22, n_symbols=40, signal=True)
    cfg = MetaConfig(h=20, min_train_days=10)
    res = evaluate_walk_forward(ds, cfg)
    assert res["folds"] == 0 and res["n_groups"] == 0
    assert res["meta"] == {}


# ---------------------------------------------------------------- 组合接口

def test_combine_meta_with_primary_matches_selection_logic():
    ds = _synthetic_dataset(n_days=20, n_symbols=40, signal=True)
    cfg = MetaConfig(h=2, k=3, min_train_days=5, n_estimators=40,
                     learning_rate=0.1, num_leaves=3, min_child_samples=20)
    model = fit_meta_model(ds[ds["date"] < "2025-01-20"], cfg)
    day = ds[ds["date"] == "2025-01-20"].copy()
    # 给全部候选补 prob，才能比较"选中 vs 未选中"（combine 只返回 top-k）
    day["prob"] = predict_meta(model, day)
    picked = combine_meta_with_primary(day, model, k=3, pool_size=40)
    assert len(picked) == 3
    assert list(picked.columns).count("prob") == 1
    # 与 evaluate 内部同一逻辑：top-3 by prob；且被选中的 prob 不低于未选中
    assert picked["prob"].is_monotonic_decreasing
    rest = day.drop(index=picked.index)
    assert picked["prob"].min() >= rest["prob"].max() - 1e-12


def test_predict_meta_uses_training_feature_order():
    ds = _synthetic_dataset(n_days=20, n_symbols=40, signal=True)
    cfg = MetaConfig(h=2, k=3, min_train_days=5, n_estimators=20,
                     learning_rate=0.1, num_leaves=3, min_child_samples=20)
    model = fit_meta_model(ds, cfg)
    # 输入列序打乱 + 多余列 → 仍能对齐
    shuffled = ds.sample(frac=1.0, axis=1, random_state=0).assign(foo=1.0)
    p1 = predict_meta(model, ds)
    p2 = predict_meta(model, shuffled)
    assert p1.shape == p2.shape == (len(ds),)
    np.testing.assert_allclose(p1, p2)
    assert set(getattr(model, "meta_features_")) <= set(CONTEXT_FEATURES)
