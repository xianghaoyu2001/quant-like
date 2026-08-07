"""市场状态（regime）检测：bull / neutral / bear 三档。

背景（P 系列）：2026-06/07 高波动熊市（沪深300 两月 -6.2%、全市场日均波动 3.6-4%、
宽度长期 <50%）与 2025-07/08 牛市段并存。同一套参数无法同时服务两种行情——
牛市需要放宽仓位与止损（让利润奔跑）、熊市需要缩仓与收紧风控。

判据（全部 as-of，决策日可计算，无未来数据）：
  - 趋势：沪深300 收盘 vs MA20/MA60（多头排列 / 空头排列）
  - 宽度：当日上涨家数占比（盘中快照；训练/回放口径用全市场日线）
  - 热度：近 20 个交易日日均涨停家数（limit_up_pool）
评分累加：趋势 ±1、宽度 ±1、热度 ±1 → 总分 ≥2 牛 / ≤-2 熊 / 其余中性。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REGIMES = ("bull", "neutral", "bear")


def detect_regime(index_bars: pd.DataFrame | None,
                  breadth: float | None = None,
                  zt_avg: float | None = None) -> str:
    """返回 'bull' / 'neutral' / 'bear'。

    index_bars: 沪深300 as-of 日线（>=70 根）；breadth: 当日上涨占比 [0,1] 或 None；
    zt_avg: 近 20 日日均涨停家数或 None。
    """
    if index_bars is None or len(index_bars) < 70:
        return "neutral"
    try:
        c = index_bars["close"].astype(float)
        ma20 = c.rolling(20).mean().iloc[-1]
        ma60 = c.rolling(60).mean().iloc[-1]
        last = c.iloc[-1]
    except Exception as e:  # noqa: BLE001
        logger.warning("regime 判据计算失败（中性）: %s", e)
        return "neutral"
    if np.isnan(ma20) or np.isnan(ma60):
        return "neutral"
    trend = 1 if (last > ma20 and ma20 > ma60) else (-1 if (last < ma20 and ma20 < ma60) else 0)
    score = trend
    if breadth is not None:
        score += 1 if breadth >= 0.55 else (-1 if breadth < 0.40 else 0)
    if zt_avg is not None:
        score += 1 if zt_avg >= 60 else (-1 if zt_avg < 30 else 0)
    if score >= 2:
        return "bull"
    if score <= -2:
        return "bear"
    return "neutral"


def regime_params(cfg: dict, regime: str) -> dict:
    """按 regime 取信号层参数覆盖（config signals.regime.<r>，缺省回退基础值）。

    返回键：position_frac / max_frac / max_positions / trailing_stop_pct / buy_top_quantile。
    """
    base = {
        "position_frac": float(cfg["signals"].get("position_frac", 0.05)),
        "max_frac": float(cfg["signals"].get("max_frac", 0.15)),
        "max_positions": int(cfg.get("risk_rules", {}).get("max_positions", 8)),
        "trailing_stop_pct": float(cfg.get("risk_rules", {}).get("trailing_stop_pct", 0.10)),
        "buy_top_quantile": float(cfg["signals"].get("buy_top_quantile", 0.95)),
    }
    over = cfg.get("signals", {}).get("regime", {}).get(regime, {}) or {}
    for k in base:
        if k in over:
            base[k] = float(over[k]) if k != "max_positions" else int(over[k])
    return base


def save_regime(store, regime: str, date: str) -> None:
    """落库（app_state），供面板展示与跨周期复用。"""
    try:
        # P：params 必须是序列（元组）——传裸字符串会被 sqlite3 展开成字符序列
        # （18 字符 = 18 个绑定），报 "Incorrect number of bindings"（部署验收发现）
        store.execute(
            "INSERT OR REPLACE INTO app_state(k, v) VALUES('regime', ?)",
            (f"{date}|{regime}",))
    except Exception as e:  # noqa: BLE001
        logger.warning("regime 落库失败: %s", e)


def current_regime(store) -> str | None:
    """读取最近一次 regime（无则 None）。"""
    try:
        row = store.query_one("SELECT v FROM app_state WHERE k='regime'")
        if row and row["v"]:
            return str(row["v"]).split("|")[-1]
    except Exception:  # noqa: BLE001
        pass
    return None
