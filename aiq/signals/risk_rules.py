"""持仓生命周期规则（P0-4）——纯规则层，不依赖模型。

卖出不应只由信号触发：连续持有、技术破位、峰值回撤、事件利空都应有
兜底退出机制。本模块在信号聚合后对持仓股追加卖出建议，全部规则可配置
（config.yaml → risk_rules），并保留原"ML 垫底强制卖出"（_holding_risk_sell）。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_hold_days(buy_date: str | None, today: str) -> int:
    """持仓交易日数（粗算：自然日→交易日折算按 5/7；精确用交易日历由调用方传）。"""
    if not buy_date:
        return 0
    try:
        from datetime import datetime
        d0 = datetime.strptime(str(buy_date)[:10], "%Y-%m-%d").date()
        d1 = datetime.strptime(str(today)[:10], "%Y-%m-%d").date()
        return int((d1 - d0).days * 5 / 7)
    except ValueError:
        return 0


def _ma(bars: pd.DataFrame | None, period: int) -> float | None:
    """收盘价 MA(period)（取 bars 最后一行；as-of 已保证无未来数据）。"""
    if bars is None or bars.empty or len(bars) < period:
        return None
    closes = bars["close"].astype(float)
    return float(closes.rolling(period).mean().iloc[-1])


def apply_risk_rules(recs: list[dict], holdings_meta: dict[str, dict],
                     bars_lookup: dict[str, pd.DataFrame] | None,
                     news_scores: dict[str, float],
                     cfg_rules: dict, today: str) -> list[dict]:
    """对持仓股应用退出规则，返回更新后的推荐列表。

    recs: combine() 输出（含 symbol/action/confidence/reasons）。
    holdings_meta: {symbol: {buy_date, avg_cost, last_price, peak_price}}。
    bars_lookup: {symbol: as-of 日线}（技术止损用；缺省跳过 MA 规则）。
    news_scores: {symbol: 当日新闻情绪 [-1,1]}（事件止损用）。
    cfg_rules: config.yaml → risk_rules 段。
    """
    rules = cfg_rules or {}
    if not rules.get("enabled", True):
        return recs
    time_stop = int(rules.get("time_stop_days", 15))
    stop_loss = float(rules.get("stop_loss_pct", 0.08))
    trailing = float(rules.get("trailing_stop_pct", 0.10))
    ma_period = int(rules.get("ma_stop_period", 20))
    event_thr = float(rules.get("event_sell_threshold", -0.4))

    out: list[dict] = []
    for r in recs:
        sym = str(r["symbol"]).zfill(6)
        meta = holdings_meta.get(sym)
        if meta is None:
            out.append(r)
            continue
        # 买入冷却期（8-3 横跳事故修复）：当日买入的股票跳过"非硬性"卖出规则
        # （MA20/时间止损），防止"买入 30 分钟后因归一化漂移反手卖"的假信号；
        # 硬性规则（成本止损/事件利空）保留。T+1 本就当日不可卖，冷却主要消噪。
        bought_today = str(meta.get("buy_date") or "")[:10] == str(today)[:10]
        reasons: list[str] = []
        # 时间止损：持有过久强制复核（当日买入冷却期内不触发）
        days = compute_hold_days(meta.get("buy_date"), today)
        if not bought_today and days >= time_stop:
            reasons.append(f"持有 {days} 交易日强制复核")
        # 成本止损
        avg_cost = meta.get("avg_cost")
        last = meta.get("last_price") or meta.get("last_close")
        if avg_cost and last and avg_cost > 0:
            pnl_pct = last / avg_cost - 1.0
            if pnl_pct <= -stop_loss:
                reasons.append(f"跌破成本 {pnl_pct:.1%}（止损线 -{stop_loss:.0%}）")
        # 移动止盈：峰值回撤
        peak = meta.get("peak_price")
        if peak and last and peak > 0 and last > avg_cost:
            dd = last / peak - 1.0
            if dd <= -trailing:
                reasons.append(f"峰值回撤 {dd:.1%}（移动止盈线 -{trailing:.0%}）")
        # 技术止损：跌破均线（当日买入冷却期内不触发）
        if not bought_today and bars_lookup is not None:
            ma = _ma(bars_lookup.get(sym), ma_period)
            if ma and last and last < ma:
                reasons.append(f"跌破 MA{ma_period}")
        # 事件止损：强利空新闻
        ns = news_scores.get(sym)
        if ns is not None and ns <= event_thr:
            reasons.append(f"新闻情绪 {ns:.2f} 强利空")
        if not reasons:
            out.append(r)
            continue
        if r["action"] != "sell":
            r["action"] = "sell"
            r["confidence"] = min(r.get("confidence", 0.0), 0.5)
        for t in reasons:
            if t not in r["reasons"]:
                r["reasons"].append(t)
        out.append(r)
    return out


def enforce_portfolio_caps(recs: list[dict], holdings_meta: dict[str, dict],
                           industry_map: dict[str, str] | None,
                           cfg_rules: dict) -> list[dict]:
    """组合层约束：单行业持仓上限、持仓数上限（超出则抑制新买入）。

    返回 recs（对超限的新买入降级为 hold，并附加原因）。
    """
    rules = cfg_rules or {}
    max_ind = float(rules.get("max_industry_frac", 0.0))
    max_pos = int(rules.get("max_positions", 0))
    if max_ind <= 0 and max_pos <= 0:
        return recs
    n_hold = len(holdings_meta)
    out = []
    for r in recs:
        sym = str(r["symbol"]).zfill(6)
        if r["action"] != "buy":
            out.append(r)
            continue
        if max_pos > 0 and n_hold >= max_pos:
            r["action"] = "hold"
            r["reasons"].append(f"持仓数已达上限 {max_pos}")
        elif max_ind > 0 and industry_map:
            ind = industry_map.get(sym, "未知")
            ind_hold = [s for s in holdings_meta if industry_map.get(s, "未知") == ind]
            if ind_hold:
                r["action"] = "hold"
                r["reasons"].append(f"行业 {ind} 已有持仓，超行业上限")
        out.append(r)
    return out
