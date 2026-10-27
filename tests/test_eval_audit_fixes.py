# -*- coding: utf-8 -*-
"""2026-10-27 评估层审计修复（task-12）回归测试。

覆盖：eval_windows（成本口径/HAC t）、eval_ab（买不到过滤/多头净收益）、
research/_eval_models_on_panels（HAC 配对）、eval_model_quality（逐日口径/H 可配）。
全部用合成数据 + importlib 直接加载 scripts/ 下的模块（它们不是包）。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ======================= eval_windows.py（D3/D4） =======================
def test_eval_windows_cost_from_config():
    ew = _load("_t_eval_windows", "scripts/eval_windows.py")
    cfg = {"backtest": {"commission_rate": 0.00025, "stamp_tax_rate": 0.0005,
                        "slippage": 0.001}}
    # 2*0.00025 + 0.0005 + 2*0.001 = 0.0030（生产口径）
    assert ew.cost_rate_from_cfg(cfg) == pytest.approx(0.0030, abs=1e-12)


def test_eval_windows_daily_alpha_uses_median_and_single_cost():
    ew = _load("_t_eval_windows2", "scripts/eval_windows.py")
    rows = []
    for d in ("2026-05-01", "2026-05-02"):
        for j in range(10):
            rows.append({"date": d, "symbol": f"{j:06d}",
                         "pred": float(j), "ret": j * 0.01})
    frame = pd.DataFrame(rows)
    out = ew._daily_alpha(frame["pred"].to_numpy(), frame, "ret", 3, 0.003)
    # 每日 top3 均值 = (7+8+9)/100 = 0.08；中位 = 4.5/100 = 0.045
    assert len(out) == 2
    assert out.iloc[0] == pytest.approx(0.08 - 0.045 - 0.003, abs=1e-12)


def test_eval_windows_paired_uses_hac_not_naive():
    ew = _load("_t_eval_windows3", "scripts/eval_windows.py")
    from aiq.ml.eval_holdout import newey_west_t
    rng = np.random.default_rng(11)
    n = 60
    diff = np.zeros(n)
    for i in range(1, n):                     # 正自相关（重叠 20 日持有期）
        diff[i] = 0.9 * diff[i - 1] + rng.normal(0.004, 0.01)
    idx = [f"2026-{1 + i // 28:02d}-{1 + i % 28:02d}" for i in range(n)]
    a = pd.Series(0.01 + diff, index=idx)
    b = pd.Series(0.01, index=idx)
    mean, t, m = ew._paired(a, b)
    assert m == n
    assert t == pytest.approx(newey_west_t(a.to_numpy() - b.to_numpy(), 20)["t_nw"],
                              rel=1e-12)
    # HAC 必须比朴素 t 保守（正自相关时）
    naive = float(np.mean(a - b) / (np.std(a - b, ddof=1) / np.sqrt(n)))
    assert abs(t) < abs(naive)


# ======================= eval_ab.py（D6/D9） =======================
def _bars(dates, opens, closes, highs=None, lows=None, limit_up=None):
    n = len(dates)
    return pd.DataFrame({
        "trade_date": list(dates),
        "open": list(opens), "high": list(highs or opens),
        "low": list(lows or opens), "close": list(closes),
        "volume": [1e6] * n, "amount": [1e8] * n,
        "limit_up": list(limit_up or ([np.nan] * n)),
    })


def test_eval_ab_tradability_filter_blocks_one_price_limit_up():
    ea = _load("_t_eval_ab", "scripts/eval_ab.py")
    d = ["2026-05-01", "2026-05-02", "2026-05-03"]
    # A：决策日 05-01 的次日（05-02）开盘 = 涨停价 → 买不到
    bars_a = _bars(d, [9.0, 11.0, 11.5], [9.0, 11.0, 11.5],
                   limit_up=[10.0, 11.0, 12.65])
    # B：次日开盘 10.2 < 涨停 11.0 → 可买
    bars_b = _bars(d, [9.0, 10.2, 10.4], [9.0, 10.4, 10.5],
                   limit_up=[10.0, 11.0, 11.44])
    lab = pd.DataFrame({"date": ["2026-05-01", "2026-05-01"],
                        "symbol": ["600001", "600002"],
                        "ret_fwd": [0.05, 0.03],
                        "y_fit": pd.array([1, 1], dtype="Int64")})
    out, stats = ea.apply_tradability_filter(lab, {"600001": bars_a,
                                                   "600002": bars_b},
                                             verbose=False)
    assert stats["n_blocked"] == 1 and stats["source"] == "limit_up"
    assert out["symbol"].tolist() == ["600002"]


def test_eval_ab_tradability_filter_fallback_without_limit_up(capsys):
    ea = _load("_t_eval_ab2", "scripts/eval_ab.py")
    d = ["2026-05-01", "2026-05-02", "2026-05-03"]
    # 无 limit_up 列：次日一字涨停（high==low, close/prev-1=10%）→ 回退口径剔除
    bars = pd.DataFrame({
        "trade_date": d,
        "open": [9.0, 9.9, 9.9], "high": [9.0, 9.9, 9.9],
        "low": [9.0, 9.9, 9.9], "close": [9.0, 9.9, 9.9],
        "volume": [1e6] * 3, "amount": [1e8] * 3,
    })
    lab = pd.DataFrame({"date": ["2026-05-01"], "symbol": ["600001"],
                        "ret_fwd": [0.1], "y_fit": pd.array([1], dtype="Int64")})
    out, stats = ea.apply_tradability_filter(lab, {"600001": bars}, verbose=True)
    assert stats["source"] == "fallback_close_pct"
    assert stats["n_blocked"] == 1 and out.empty
    assert "limit_up" in capsys.readouterr().out


def test_eval_ab_long_net_portfolio_returns_tradable_metrics():
    ea = _load("_t_eval_ab3", "scripts/eval_ab.py")
    rows = []
    rng = np.random.default_rng(3)
    for i in range(8):
        d = f"2026-05-{i + 1:02d}"
        for j in range(40):
            rows.append({"date": d, "symbol": f"{j:06d}",
                         "pred": float(j),
                         "ret_fwd": 0.001 * j + rng.normal(0, 0.005)})
    frame = pd.DataFrame(rows)
    panel = {"frame": frame, "raw_target": "ret_fwd", "h": 2,
             "cost_rate": 0.003, "target": "ret_fwd_ind_neutral"}
    r = ea.long_net_portfolio(panel, frame["pred"].to_numpy(), 5, turnover=1.0)
    assert r is not None and r["h"] == 2
    assert r["n_periods"] == 4                    # 8 个决策日按 h=2 抽样
    assert r["mdd"] <= 0 and r["cost_rate"] == pytest.approx(0.003)
    assert r["total_ret"] is not None and "sharpe" in r


# ================= research/_eval_models_on_panels.py（D5） =================
def test_research_paired_uses_hac_and_target_guard():
    rp = _load("_t_research_panels", "research/_eval_models_on_panels.py")
    from aiq.ml.eval_holdout import newey_west_t
    rng = np.random.default_rng(7)
    n = 40
    eps = np.zeros(n)
    for i in range(1, n):
        eps[i] = 0.8 * eps[i - 1] + rng.normal(0, 0.01)
    series_a = {f"2026-05-{i + 1:02d}": float(0.05 + eps[i]) for i in range(n)}
    series_b = {f"2026-05-{i + 1:02d}": 0.05 for i in range(n)}
    mean, t, m = rp.paired({"series": series_a}, {"series": series_b})
    assert m == n
    diff = np.array([series_a[k] - series_b[k] for k in sorted(series_a)])
    assert t == pytest.approx(newey_west_t(diff, 20)["t_nw"], rel=1e-12)


# ================= eval_model_quality.py（D1/D14） =================
def test_eval_model_quality_h_not_hardcoded():
    emq = _load("_t_eval_quality", "scripts/eval_model_quality.py")
    # D1：H 必须来自 cfg（模块级不得再硬编码 H=5）
    assert not hasattr(emq, "H")


def test_eval_model_quality_layer_returns_per_day_market_mean():
    emq = _load("_t_eval_quality2", "scripts/eval_model_quality.py")
    rows = []
    # day1: 40 只全部 +2%；day2: 100 只全部 -1%
    # pooled 均值 = (40*0.02 + 100*(-0.01))/140 ≈ -0.00143
    # 逐日再平均 = (0.02 + (-0.01))/2 = +0.005（D14 修复后的口径）
    for j in range(40):
        rows.append({"date": "2026-05-01", "symbol": f"{j:06d}",
                     "pred": float(j), "ret_fwd": 0.02})
    for j in range(100):
        rows.append({"date": "2026-05-02", "symbol": f"{j:06d}",
                     "pred": float(j), "ret_fwd": -0.01})
    r = emq.layer_returns(pd.DataFrame(rows), "pred")
    assert r["mkt_ret"] == pytest.approx(0.005, abs=1e-12)
    assert r["spread"] == pytest.approx(r["top_ret"] - 0.005, abs=1e-12)
