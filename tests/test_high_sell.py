"""高位抛售（进攻型退出）单测——验证默认关、开启后按规则触发。

P 2026-08-15：进攻型退出（RSI超买/乖离率/动量衰竭）加入 exit_reasons 单一实现，
默认关（不改变现有行为）；开启后仅在浮盈时触发、当日买入冷却。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from aiq.portfolio.rules import exit_reasons


def _mk_close(up: float = 0.01, n: int = 80, vol: float = 0.005) -> pd.Series:
    """单调上行收盘序列（RSI 高、乖离率高、动量正）。"""
    rng = np.random.default_rng(0)
    rets = rng.normal(up, vol, n)
    return pd.Series(np.cumprod(1 + rets) * 100)


def _rsi(closes: pd.Series, period: int = 14) -> float:
    delta = closes.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain.iloc[-1] / loss.iloc[-1] if loss.iloc[-1] > 0 else None
    return float(100 - 100 / (1 + rs)) if rs is not None else 100.0


def _base_rules() -> dict:
    return {"enabled": True, "time_stop_days": 15, "stop_loss_pct": 0.08,
            "trailing_stop_pct": 0.10, "ma_stop_period": 20}


def test_default_off_no_high_sell():
    """默认（无 sell_high_* 键）时高位抛售不触发——即使 rsi14 极高。"""
    closes = _mk_close()
    rsi = _rsi(closes)
    assert rsi > 75, "测试数据 RSI 应超买"
    reasons = exit_reasons(close=float(closes.iloc[-1]), avg_cost=100.0,
                           peak=float(closes.iloc[-1]), days_held=10,
                           bought_today=False, ma20=None, ma20_prev=None,
                           news_score=None, rules=_base_rules(),
                           rsi14=rsi, bias_ma20=0.25, mom5=0.02, mom20=0.3)
    assert not any("高位抛售" in r for r in reasons), "默认关时不应触发高位抛售"


def test_rsi_overbought_triggers_when_on():
    """sell_high_rsi=True 且 RSI>75 → 触发。"""
    closes = _mk_close()
    rsi = _rsi(closes)
    rules = {**_base_rules(), "sell_high_rsi": True, "sell_high_rsi_threshold": 75}
    reasons = exit_reasons(close=float(closes.iloc[-1]), avg_cost=100.0,
                           peak=float(closes.iloc[-1]), days_held=10,
                           bought_today=False, ma20=None, ma20_prev=None,
                           news_score=None, rules=rules,
                           rsi14=rsi, bias_ma20=None, mom5=None, mom20=None)
    assert any("RSI超买" in r for r in reasons), "RSI 超买应触发高位抛售"


def test_bias_overbought_triggers_when_on():
    """sell_high_bias=0.18 且乖离率>0.18 → 触发。"""
    rules = {**_base_rules(), "sell_high_bias": 0.18}
    reasons = exit_reasons(close=130.0, avg_cost=100.0,
                           peak=135.0, days_held=10,
                           bought_today=False, ma20=110.0, ma20_prev=109.0,
                           news_score=None, rules=rules,
                           rsi14=None, bias_ma20=0.182, mom5=None, mom20=None)
    assert any("乖离率" in r for r in reasons), "乖离率超限应触发高位抛售"


def test_momentum_fade_triggers_when_on():
    """sell_high_mom=True 且 5日转负/20日仍高 → 触发。"""
    rules = {**_base_rules(), "sell_high_mom": True}
    reasons = exit_reasons(close=120.0, avg_cost=100.0,
                           peak=125.0, days_held=10,
                           bought_today=False, ma20=None, ma20_prev=None,
                           news_score=None, rules=rules,
                           rsi14=None, bias_ma20=None, mom5=-0.02, mom20=0.15)
    assert any("动量衰竭" in r for r in reasons), "动量衰竭应触发高位抛售"


def test_not_profitable_no_high_sell():
    """亏损持仓不触发高位抛售（避开割肉后追高反向暴露）。"""
    rules = {**_base_rules(), "sell_high_rsi": True}
    closes = _mk_close()
    rsi = _rsi(closes)
    reasons = exit_reasons(close=float(closes.iloc[-1]), avg_cost=500.0,  # 深亏
                           peak=float(closes.iloc[-1]), days_held=10,
                           bought_today=False, ma20=None, ma20_prev=None,
                           news_score=None, rules=rules,
                           rsi14=rsi, bias_ma20=0.3, mom5=0.02, mom20=0.3)
    assert not any("高位抛售" in r for r in reasons), "亏损持仓不应触发高位抛售"


def test_bought_today_cooloff():
    """当日买入（bought_today=True）不触发高位抛售（冷却防假信号）。"""
    rules = {**_base_rules(), "sell_high_rsi": True}
    closes = _mk_close()
    rsi = _rsi(closes)
    reasons = exit_reasons(close=float(closes.iloc[-1]), avg_cost=100.0,
                           peak=float(closes.iloc[-1]), days_held=0,
                           bought_today=True, ma20=None, ma20_prev=None,
                           news_score=None, rules=rules,
                           rsi14=rsi, bias_ma20=0.3, mom5=0.02, mom20=0.3)
    assert not any("高位抛售" in r for r in reasons), "当日买入冷却不应触发"
