"""持仓生命周期规则——单一实现（2026-08-12 重写）。

此前同一套"何时卖"逻辑存在三份：risk_rules.apply_risk_rules（实盘）、
backtest.engine 风控钩子（回测）、decision 过滤链——语义分叉 6 处
（动态止盈公式/买入冷却/持有天数/MA 方向/事件阈值/替换条件）。
本模块为纯函数规则集：回测引擎与实盘 stages 各自"组装输入→调用同一函数"。
"""
from __future__ import annotations


def exit_reasons(*, close: float, avg_cost: float | None, peak: float | None,
                 days_held: int, bought_today: bool,
                 ma20: float | None, ma20_prev: float | None,
                 news_score: float | None, rules: dict) -> list[str]:
    """持仓退出规则——唯一实现。返回触发理由列表（空=不卖）。

    rules 键：time_stop_days / stop_loss_pct / trailing_stop_pct /
    ma_stop_period / event_sell_threshold（与 config risk_rules 同名）。
    语义对齐实盘 apply_risk_rules 原有行为（逐条搬移，非新设计）。
    """
    time_stop = int(rules.get("time_stop_days", 15))
    stop_loss = float(rules.get("stop_loss_pct", 0.08))
    trailing = float(rules.get("trailing_stop_pct", 0.10))
    event_thr = float(rules.get("event_sell_threshold", -0.4))
    reasons: list[str] = []

    # 时间止损：持有过久强制复核（当日买入冷却期内不触发）
    if not bought_today and days_held >= time_stop:
        reasons.append(f"持有 {days_held} 交易日强制复核")
    # 成本止损
    if avg_cost and avg_cost > 0:
        pnl_pct = close / avg_cost - 1.0
        if pnl_pct <= -stop_loss:
            reasons.append(f"跌破成本 {pnl_pct:.1%}（止损线 -{stop_loss:.0%}）")
    # 动态止盈：峰值回撤（盈利越厚线越紧）
    if peak and peak > 0 and avg_cost and close > avg_cost:
        pnl_pct2 = close / avg_cost - 1.0
        dyn_trail = max(0.05, trailing * (1.0 - min(max(pnl_pct2, 0.0), 0.4)))
        dd = close / peak - 1.0
        if dd <= -dyn_trail:
            reasons.append(
                f"峰值回撤 {dd:.1%}（动态止盈 -{dyn_trail:.0%}，浮盈 {pnl_pct2:.0%}）")
    # 技术止损：跌破均线（当日买入冷却 + 最小持有期 2 交易日；仅均线走平/向上）
    if not bought_today and days_held >= 2 \
            and ma20 is not None and ma20_prev is not None \
            and close < ma20 and ma20 >= ma20_prev * 0.995:
        reasons.append(f"跌破 MA{rules.get('ma_stop_period', 20)}（{ma20:.2f}，均线走平/向上）")
    # 事件止损：强利空新闻
    if news_score is not None and news_score <= event_thr:
        reasons.append(f"新闻情绪 {news_score:.2f} 强利空")
    return reasons


def should_replace(holding_score: float | None, new_min_score: float) -> bool:
    """不卖高买低：holding_score 为 None 或 < new_min_score 才替换。"""
    if holding_score is None:
        return True
    return float(holding_score) < new_min_score


def free_slots(n_hold: int, n_sell: int, max_positions: int) -> int:
    """本批可放行的新买名额 = max(0, max_positions - n_hold + n_sell)。"""
    if max_positions <= 0:
        return 1 << 30  # 不限制
    return max(0, max_positions - n_hold + n_sell)
