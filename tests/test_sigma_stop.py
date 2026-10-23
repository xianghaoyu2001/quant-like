"""T1 波动率归一化回归：σ 估计 / σ 止损 / 仓位∝1/σ（2026-10-23）。

依据（225 笔历史买入实测）：固定 -8%/-12% 止损 ≈ 0.46σ（20 日持有期波动），
89.8% 的持仓止损距离 <1σ、0% 超过 2σ；零漂移下 0.46σ 的噪声触发概率 ≈32%，
与实测主板止损触发率 29% 吻合——固定止损线主要在给噪声买单。

本文件的两条主锁：
1. **默认关闭**：stop_loss_sigma=0 / position_risk_target=0 时行为与改造前逐字
   一致（防静默改实盘）。
2. **σ 由 bars 现算**（不依赖 f_volatility_20）、**缺数据回退固定百分比**
   （风控不得静默失效）、**σ_h = σ_daily·√h**。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aiq.portfolio.rules import (exit_reasons, sigma_daily_from_bars,
                                 sigma_horizon, sigma_position_fracs)
from aiq.signals.risk_rules import (apply_risk_rules, holdings_sigma_ann,
                                    holdings_sigma_h, sigma_sizing_fracs)

# 只保留成本止损的干净规则集（关掉时间止损/均线/移动止盈/事件/高位抛售）
BASE_RULES = {
    "time_stop_days": 10_000,
    "stop_loss_pct": 0.08,
    "trailing_stop_pct": 0.0,
    "ma_stop_period": 0,
    "event_sell_threshold": -1.0,
    "sell_high_rsi": False,
    "sell_high_bias": 0.0,
    "sell_high_mom": False,
}


def _bars(closes) -> pd.DataFrame:
    closes = np.asarray(closes, dtype=float)
    dates = pd.bdate_range("2026-01-02", periods=len(closes))
    return pd.DataFrame({"trade_date": dates, "close": closes})


def _walk(n: int, sigma_d: float, seed: int = 7, start: float = 100.0) -> pd.DataFrame:
    """零漂移几何随机游走日线（σ_daily 已知，便于核对现算 σ）。"""
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0, sigma_d, n)
    return _bars(start * np.cumprod(1.0 + rets))


def _exit(rules: dict, *, close: float, avg_cost: float,
          sigma_h: float | None = None, days_held: int = 5) -> list[str]:
    return exit_reasons(close=close, avg_cost=avg_cost, peak=None,
                        days_held=days_held, bought_today=False,
                        ma20=None, ma20_prev=None, news_score=None,
                        rules=rules, sigma_h=sigma_h)


def _only_cost_stop(reasons: list[str]) -> bool:
    return any(r.startswith("跌破成本") for r in reasons)


# ---------------------- 默认关闭（回归锁，防静默改实盘） ----------------------

def test_schema_defaults_are_off():
    """两个新开关的 schema 默认值必须是 0（关闭）。"""
    from aiq.config_schema import AppConfig

    rr = AppConfig().risk_rules
    assert rr.stop_loss_sigma == 0.0
    assert rr.position_risk_target == 0.0
    assert rr.stop_sigma_horizon == 20
    assert rr.sigma_window_days == 60


def test_fixed_pct_behaviour_unchanged_when_sigma_off():
    """stop_loss_sigma=0：即便传了 sigma_h 也走原固定百分比，触发点逐字不变。"""
    rules = dict(BASE_RULES)                      # stop_loss_sigma 缺省 = 0
    assert _only_cost_stop(_exit(rules, close=91.9, avg_cost=100.0))       # -8.1% 触发
    assert not _only_cost_stop(_exit(rules, close=92.1, avg_cost=100.0))   # -7.9% 不触发
    # 传了 σ_h（如 2σ = 20%）也不得改变固定口径
    assert _only_cost_stop(_exit(rules, close=91.9, avg_cost=100.0, sigma_h=0.10))
    assert "止损线 -8.0%" in _exit(rules, close=91.9, avg_cost=100.0)[0]


# ---------------------------- σ 估计（bars 现算） ----------------------------

def test_sigma_daily_matches_manual_std():
    """σ_daily = 近 60 日收益标准差（样本口径 ddof=1）。"""
    bars = _walk(200, sigma_d=0.02, seed=11)
    got = sigma_daily_from_bars(bars, window=60)
    manual = float(bars["close"].astype(float).pct_change().dropna().tail(60).std(ddof=1))
    assert got == pytest.approx(manual, rel=1e-9)
    assert got == pytest.approx(0.02, rel=0.35)   # 与生成参数同量级


def test_sigma_daily_sorts_by_trade_date():
    """乱序 bars 不得造出假跳变（pct_change 顺序陷阱）——重排后 σ 必须一致。"""
    bars = _walk(120, sigma_d=0.015, seed=3)
    shuffled = bars.sample(frac=1.0, random_state=0).reset_index(drop=True)
    assert not shuffled["trade_date"].is_monotonic_increasing
    assert sigma_daily_from_bars(shuffled) == pytest.approx(
        sigma_daily_from_bars(bars), rel=1e-9)


@pytest.mark.parametrize("n", [0, 5, 20])
def test_sigma_daily_insufficient_data_returns_none(n):
    assert sigma_daily_from_bars(_bars([100.0 + i for i in range(n)])) is None


def test_sigma_daily_handles_none_and_missing_column():
    assert sigma_daily_from_bars(None) is None
    assert sigma_daily_from_bars(pd.DataFrame({"open": [1.0, 2.0] * 40})) is None


def test_sigma_horizon_scales_with_sqrt_h():
    assert sigma_horizon(0.02, 20) == pytest.approx(0.02 * np.sqrt(20))
    assert sigma_horizon(0.02, 1) == pytest.approx(0.02)
    assert sigma_horizon(None, 20) is None
    assert sigma_horizon(0.0, 20) is None


# ------------------------------- σ 止损 -------------------------------

def test_sigma_stop_line_is_k_times_sigma_h():
    """止损线 = k·σ_h：2σ(σ_h=10%) = -20%，-19% 不触发、-21% 触发。"""
    rules = dict(BASE_RULES, stop_loss_sigma=2.0, stop_loss_pct=0.08)
    assert not _only_cost_stop(_exit(rules, close=81.0, avg_cost=100.0, sigma_h=0.10))
    assert _only_cost_stop(_exit(rules, close=79.0, avg_cost=100.0, sigma_h=0.10))
    reason = _exit(rules, close=79.0, avg_cost=100.0, sigma_h=0.10)[0]
    assert "2σ" in reason and "-20.0%" in reason


def test_sigma_stop_k_controls_distance():
    """同一 σ_h 下 k 越大止损越远（1.5σ 先触发，2σ 不触发）。"""
    close, cost = 81.0, 100.0                     # -19%
    assert _only_cost_stop(_exit(dict(BASE_RULES, stop_loss_sigma=1.5),
                                 close=close, avg_cost=cost, sigma_h=0.12))
    assert not _only_cost_stop(_exit(dict(BASE_RULES, stop_loss_sigma=2.0),
                                     close=close, avg_cost=cost, sigma_h=0.12))


def test_sigma_missing_falls_back_to_fixed_pct():
    """σ 不可用（None）→ 回退固定 stop_loss_pct，绝不静默失效。"""
    rules = dict(BASE_RULES, stop_loss_sigma=2.0)
    assert _only_cost_stop(_exit(rules, close=91.0, avg_cost=100.0, sigma_h=None))
    # σ=0 / NaN 同样回退
    assert _only_cost_stop(_exit(rules, close=91.0, avg_cost=100.0, sigma_h=0.0))
    assert _only_cost_stop(_exit(rules, close=91.0, avg_cost=100.0,
                                 sigma_h=float("nan")))


def test_sigma_stop_with_pct_disabled():
    """stop_loss_pct=0 + σ 模式 → 只有 σ 线生效（纯 σ 口径）。"""
    rules = dict(BASE_RULES, stop_loss_pct=0.0, stop_loss_sigma=2.0)
    assert not _only_cost_stop(_exit(rules, close=91.0, avg_cost=100.0, sigma_h=0.10))
    assert _only_cost_stop(_exit(rules, close=79.0, avg_cost=100.0, sigma_h=0.10))


# ------------------- 实盘入口 apply_risk_rules：σ 由 bars 现算 -------------------

def _meta(avg_cost: float, last: float) -> dict[str, dict]:
    return {"600001": {"buy_date": None, "avg_cost": avg_cost,
                       "last_price": last, "peak_price": avg_cost, "qty": 1000}}


def test_apply_risk_rules_uses_sigma_from_bars():
    """端到端：低波动股（σ_daily≈1%）在 -8.5% 时，固定 8% 触发、2σ(≈8.9%) 不触发。

    这正是"止损在给噪声买单"的机制：同一根 -8% 线对低波动股太紧、对高波动股太松。
    """
    quiet = _walk(200, sigma_d=0.010, seed=5)          # σ_h ≈ 1.0%×√20 ≈ 4.5%
    recs = [{"symbol": "600001", "action": "hold", "confidence": 0.5,
             "reasons": [], "raw_score": 0.9, "final_score": 0.9}]
    bars_lookup = {"600001": quiet}
    fixed = dict(BASE_RULES, stop_loss_sigma=0.0)
    sigma = dict(BASE_RULES, stop_loss_sigma=2.0, sigma_window_days=60,
                 stop_sigma_horizon=20)
    bad = _meta(avg_cost=100.0, last=91.5)             # -8.5%
    out_fixed = apply_risk_rules([dict(r) for r in recs], bad, bars_lookup, {},
                                 fixed, "2026-10-23")
    out_sigma = apply_risk_rules([dict(r) for r in recs], bad, bars_lookup, {},
                                 sigma, "2026-10-23")
    assert out_fixed[0]["action"] == "sell"            # 固定 -8% 被噪声打掉
    assert out_sigma[0]["action"] == "hold"            # 2σ≈-8.9% 不触发
    assert any("跌破成本" in x for x in out_fixed[0]["reasons"])


def test_apply_risk_rules_highvol_stock_survives_fixed_stop():
    """高波动股（σ_daily≈4%）：-8.5% 只是 0.5σ，σ 模式远未触发（2σ≈-36%）。"""
    wild = _walk(200, sigma_d=0.040, seed=9)
    rules = dict(BASE_RULES, stop_loss_sigma=2.0)
    recs = [{"symbol": "600001", "action": "hold", "confidence": 0.5,
             "reasons": [], "raw_score": 0.9, "final_score": 0.9}]
    out = apply_risk_rules(recs, _meta(100.0, 91.5), {"600001": wild}, {}, rules,
                           "2026-10-23")
    assert out[0]["action"] == "hold"


def test_apply_risk_rules_sigma_missing_bars_falls_back():
    """持仓无 bars（停牌/缺行情）→ σ 不可用 → 仍按固定 -8% 出止损。"""
    rules = dict(BASE_RULES, stop_loss_sigma=2.0)
    recs = [{"symbol": "600001", "action": "hold", "confidence": 0.5,
             "reasons": [], "raw_score": 0.9, "final_score": 0.9}]
    out = apply_risk_rules(recs, _meta(100.0, 91.0), {}, {}, rules, "2026-10-23")
    assert out[0]["action"] == "sell"


def test_holdings_sigma_h_uses_bars_and_horizon():
    bars = _walk(200, sigma_d=0.02, seed=13)
    got = holdings_sigma_h({"600001": bars}, ["600001"],
                           {"sigma_window_days": 60, "stop_sigma_horizon": 20})
    sd = sigma_daily_from_bars(bars, 60)
    assert got["600001"] == pytest.approx(sd * np.sqrt(20))
    assert holdings_sigma_h({}, ["600001"], {})["600001"] is None


# ------------- 噪声触发率（复现 32% 的独立数字：0.46σ ≈ 固定 -8%） -------------

def test_fixed_stop_noise_rate_matches_theory():
    """零漂移随机游走：固定 -8%（=0.48σ_h）的噪声触发率 ≈32%（终值口径），
    逐日收盘检查（路径触及口径）再翻倍——这正是生产里 29% 触发率的量级来源。

    终值口径：P(r_20 ≤ -0.46σ) = Φ(-0.46) ≈ 32%（与实测 29% 吻合）；
    路径口径：反射原理 → ≈2×Φ(-a/σ_h)，故按日收盘检查的触发率更高。
    两口径都远高于 2σ，说明固定止损线的触发主要是噪声。
    """
    rng = np.random.default_rng(2026)
    n_path, n_day, sig_d = 20_000, 20, 0.0375    # σ_h(20) = 0.0375×√20 ≈ 16.8%
    rets = rng.normal(0.0, sig_d, size=(n_path, n_day))
    cum = np.cumprod(1.0 + rets, axis=1) - 1.0
    p_terminal_fixed = float((cum[:, -1] <= -0.08).mean())
    p_path_fixed = float((cum.min(axis=1) <= -0.08).mean())
    p_path_sigma = float((cum.min(axis=1) <= -2.0 * sig_d * np.sqrt(20)).mean())
    assert 0.27 <= p_terminal_fixed <= 0.37, \
        f"终值口径应 ≈32%（Φ(-0.48)），实测 {p_terminal_fixed:.1%}"
    assert p_path_fixed > p_terminal_fixed, "路径触及口径必须高于终值口径（反射原理）"
    assert p_path_sigma < p_path_fixed / 4, \
        f"2σ 触发率应远低于固定线（{p_path_sigma:.1%} vs {p_path_fixed:.1%}）"


# --------------------------- 仓位 ∝ 1/σ ---------------------------

def test_position_fracs_off_by_default():
    """position_risk_target=0 → 全部返回基础仓位（与旧行为逐字一致）。"""
    sig = {"A": 0.20, "B": 0.60}
    assert sigma_position_fracs(sig, 0.05, {}) == {"A": 0.05, "B": 0.05}
    assert sigma_position_fracs(sig, 0.05, {"position_risk_target": 0.0}) == {
        "A": 0.05, "B": 0.05}


def test_position_fracs_are_inverse_sigma_with_clamps():
    """position_frac_i = target/σ_i，上下限 = 基础仓位 × {0.5, 2.0}。"""
    sig = {"LOW": 0.10, "MID": 0.40, "HIGH": 1.20}
    rules = {"position_risk_target": 0.02, "position_sigma_floor_mult": 0.5,
             "position_sigma_cap_mult": 2.0}
    out = sigma_position_fracs(sig, 0.05, rules)
    assert out["LOW"] == pytest.approx(0.10)      # 0.02/0.10=0.20 → 上限 0.10
    assert out["MID"] == pytest.approx(0.05)      # 0.02/0.40=0.05
    assert out["HIGH"] == pytest.approx(0.025)    # 0.02/1.20=0.0167 → 下限 0.025
    # 5 倍波动差 → 仓位仍被夹在 4 倍内（防单只爆仓/过度集中）
    assert out["LOW"] / out["HIGH"] == pytest.approx(4.0)


def test_position_fracs_missing_sigma_uses_base():
    out = sigma_position_fracs({"A": None, "B": 0.0, "C": float("nan"), "D": 0.4},
                               0.05, {"position_risk_target": 0.02})
    assert out["A"] == out["B"] == out["C"] == 0.05
    assert out["D"] == pytest.approx(0.05)


def test_sigma_sizing_end_to_end_from_bars():
    """接线入口：σ 由 bars 现算；关闭时回到基础仓位。"""
    quiet = _walk(120, sigma_d=0.01, seed=21)
    wild = _walk(120, sigma_d=0.04, seed=22)
    bars = {"600001": quiet, "600002": wild}
    off = sigma_sizing_fracs(bars, ["600001", "600002"], 0.05, {})
    assert off == {"600001": 0.05, "600002": 0.05}
    on = sigma_sizing_fracs(bars, ["600001", "600002"], 0.05,
                            {"position_risk_target": 0.02})
    assert on["600001"] > on["600002"]            # 低波动 → 高仓位
    assert 0.025 <= on["600002"] < 0.10 + 1e-9
    assert 0.025 <= on["600001"] <= 0.10 + 1e-9


def test_holdings_sigma_ann_scales_by_sqrt252():
    bars = _walk(200, sigma_d=0.02, seed=31)
    ann = holdings_sigma_ann({"600001": bars}, ["600001"], {})
    assert ann["600001"] == pytest.approx(sigma_daily_from_bars(bars, 60) * np.sqrt(252))
