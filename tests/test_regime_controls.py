"""P 系列回归测试：8-3 归一化漂移事故、池内归一化、新闻 clamp、regime、突破特征。

事故复盘（2026-08-03）：605566 原始分 0.2529 稳定，但全市场归一化分 0.998→0.006，
旧版单条件持仓风控（归一化 <0.25 即强制卖出）把高分持仓清仓。修复 = 双条件
（归一化垫底 AND 原始分低）+ 池内归一化 + 快照中性化。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aiq.signals.aggregator import combine, rank_normalize, _normalize_pool
from aiq.signals.risk_rules import holding_risk_sell
from aiq.signals.regime import detect_regime, regime_params


# ---------------- 8-3 事故：持仓风控双条件 ----------------

def test_holding_risk_605566_scenario_not_sold():
    """605566 案例：归一化 0.006 但原始分 0.2529 稳定 → 不得强制卖出（双条件守卫）。"""
    recs = [{"symbol": "605566", "action": "hold", "confidence": 0.5,
             "reasons": [], "ml_score": 0.006, "raw_score": 0.2529}]
    out = holding_risk_sell(recs, {"605566"}, threshold=0.25, raw_threshold=0.15)
    assert out[0]["action"] == "hold", "归一化低但原始分达标时不得强制卖出"


def test_holding_risk_low_raw_sold():
    """归一化垫底且原始分也低（<0.15）→ 强制卖出。"""
    recs = [{"symbol": "600000", "action": "hold", "confidence": 0.5,
             "reasons": [], "ml_score": 0.01, "raw_score": 0.05}]
    out = holding_risk_sell(recs, {"600000"}, threshold=0.25, raw_threshold=0.15)
    assert out[0]["action"] == "sell"


def test_holding_risk_high_norm_not_sold():
    """归一化分高（0.9）→ 无论如何不触发风控卖出。"""
    recs = [{"symbol": "600000", "action": "hold", "confidence": 0.5,
             "reasons": [], "ml_score": 0.9, "raw_score": 0.05}]
    out = holding_risk_sell(recs, {"600000"}, threshold=0.25, raw_threshold=0.15)
    assert out[0]["action"] == "hold"


# ---------------- 池内归一化（分布平移稳定性） ----------------

def test_normalize_pool_stability_under_market_shift():
    """全市场分布整体上移时，个股的全市场分位会剧变（605566：0.998→0.006），
    池内归一化保持中性（≥0.5），不会触发风控。"""
    rng = np.random.default_rng(42)
    others_low = {f"60{i:04d}": float(rng.uniform(0.1, 0.2)) for i in range(1000)}
    others_high = {f"60{i:04d}": float(rng.uniform(0.85, 0.95)) for i in range(1000)}
    target = "605566"
    raw = 0.2529  # 8-3 事故的真实原始分（全市场分位变动时纹丝不动）
    scores_low = {target: raw, **others_low}
    scores_high = {target: raw, **others_high}
    # 旧行为：全市场归一化
    full_low = rank_normalize(scores_low)[target]
    full_high = rank_normalize(scores_high)[target]
    # 新行为：池内归一化
    pool_low = _normalize_pool(scores_low, None, 5, None)[target]
    pool_high = _normalize_pool(scores_high, None, 5, None)[target]
    assert full_high < 0.05, f"旧全市场归一化在整体上移时应崩到垫底（实际 {full_high:.3f}）"
    assert pool_high >= 0.5, f"池内归一化应保持中性（实际 {pool_high:.3f}）"
    assert pool_low > 0.9, f"低分布里 target 应在池内前列（实际 {pool_low:.3f}）"


def test_normalize_pool_holdings_always_in_pool():
    """持仓股无论原始分多低都留在池内（防排名池外被兜底 0.5 抹平）。"""
    scores = {f"60{i:04d}": float(i) / 1000 for i in range(1, 300)}
    scores["600001"] = 0.001
    out = _normalize_pool(scores, {"600001"}, 5, None)
    assert "600001" in out and out["600001"] >= 0.0


# ---------------- 新闻分 clamp ----------------

def test_news_clamp_bounds_contribution():
    """重写语义（2026-08-04）：news 不进 final_score——极端利空新闻只进 reasons。"""
    recs = combine({"600519": 1.0, "600001": 0.1, "600002": 0.2},
                   news_scores={"600519": -0.9},
                   news_clamp=0.3)
    r = next(x for x in recs if x["symbol"] == "600519")
    assert r["news_score"] == pytest.approx(-0.9, abs=1e-6)  # 原值保留（信息字段）
    assert "新闻(-0.90)" in r["reasons"][0]


def test_news_clamp_zero_disables():
    """news_clamp=0 时新闻完全不参与（兼容关闭场景）。"""
    recs = combine({"600519": 1.0, "600001": 0.1, "600002": 0.2},
                   news_scores={"600519": -0.9},
                   w_ml=0.45, w_news=0.3, w_agent=0.25,
                   buy_threshold=0.65, sell_threshold=0.35,
                   news_clamp=0.0)
    r = next(x for x in recs if x["symbol"] == "600519")
    assert r["final_score"] == pytest.approx(1.0, abs=1e-6)  # 重写：final=ML 排名


# ---------------- regime 检测与参数表 ----------------

def _index_df(closes: list[float]) -> pd.DataFrame:
    n = len(closes)
    return pd.DataFrame({
        "trade_date": pd.bdate_range("2025-01-01", periods=n),
        "close": closes,
    })


def test_regime_detect_bull():
    idx = _index_df([100 + 0.3 * i for i in range(80)])  # 稳定上行
    assert detect_regime(idx, breadth=0.6, zt_avg=80) == "bull"


def test_regime_detect_bear():
    idx = _index_df([200 - 0.5 * i for i in range(80)])  # 持续下行
    assert detect_regime(idx, breadth=0.3, zt_avg=20) == "bear"


def test_regime_detect_neutral_when_conflicting():
    idx = _index_df([100 + 0.3 * i for i in range(80)])  # 趋势向上
    # 宽度极差 + 涨停冷清 → 抵消 → 中性
    assert detect_regime(idx, breadth=0.2, zt_avg=15) == "neutral"


def test_regime_params_override():
    cfg = {
        "signals": {"position_frac": 0.05, "max_frac": 0.15,
                    "buy_top_quantile": 0.95,
                    "regime": {"bull": {"position_frac": 0.08,
                                        "max_positions": 10,
                                        "trailing_stop_pct": 0.15,
                                        "buy_top_quantile": 0.90},
                               "bear": {"position_frac": 0.03}}},
        "risk_rules": {"max_positions": 8, "trailing_stop_pct": 0.10},
    }
    bull = regime_params(cfg, "bull")
    assert bull["position_frac"] == pytest.approx(0.08)
    assert bull["max_positions"] == 10
    assert bull["trailing_stop_pct"] == pytest.approx(0.15)
    assert bull["buy_top_quantile"] == pytest.approx(0.90)
    bear = regime_params(cfg, "bear")
    assert bear["position_frac"] == pytest.approx(0.03)
    assert bear["max_positions"] == 8          # 未覆盖 → 回退基础值
    neu = regime_params(cfg, "neutral")
    assert neu["position_frac"] == pytest.approx(0.05)


# ---------------- 突破特征 ----------------

def test_breakout_features():
    from aiq.features.technical import features_bulk
    n = 120
    closes = [10.0 + i * 0.01 for i in range(n)]
    closes[-3] = 12.0      # 新高
    closes[-2] = 12.3
    closes[-1] = 12.8      # 突破前高
    vols = [1000.0] * n
    vols[-1] = 5000.0      # 放量
    df = pd.DataFrame({
        "trade_date": pd.bdate_range("2025-01-01", periods=n),
        "open": closes, "high": [c * 1.01 for c in closes],
        "low": [c * 0.99 for c in closes], "close": closes,
        "volume": vols,
    })
    fb = features_bulk(df)
    last = fb.iloc[-1]
    assert last["f_breakout_20"] == 1.0
    assert last["f_vol_ratio_5"] > 1.0
    assert last["f_high_20d_dist"] > -0.01
