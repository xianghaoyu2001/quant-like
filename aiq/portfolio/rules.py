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
                 news_score: float | None, rules: dict,
                 rsi14: float | None = None,
                 bias_ma20: float | None = None,
                 mom5: float | None = None,
                 mom20: float | None = None) -> list[str]:
    """持仓退出规则——唯一实现。返回触发理由列表（空=不卖）。

    rules 键：time_stop_days / stop_loss_pct / trailing_stop_pct /
    ma_stop_period / event_sell_threshold（与 config risk_rules 同名）。
    语义对齐实盘 apply_risk_rules 原有行为（逐条搬移，非新设计）。

    P（2026-08-15 高位抛售，默认关）：进攻型退出——高位主动了结，非防守。
      - sell_high_rsi: bool      RSI(14)>阈值（默认75）→ 超买抛售
      - sell_high_bias: float    乖离率 |close/MA20-1| 超阈值（默认0.18）→ 抛售
      - sell_high_mom: bool      动量衰竭：5日收益<0 且 20日收益>10%（顶部滞涨）→ 抛售
    三个开关默认 false/0（不改变现有行为）；rsi14/bias_ma20/mom5/mom20 由调用方
    （回测 engine / 实盘 apply_risk_rules）按 as-of 序列计算传入，None=跳过。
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
    # P（2026-08-15 A/B）：trailing_fixed=true 时用 backtrader/vnpy 式固定比例
    # 移动止损（stop = peak×(1-trailing)，dd<=-trailing 触发）——对比"浮盈越厚线越紧"
    # 的动态止盈，实证哪种更优。trailing_stop_pct<=0 = 关闭移动止损。
    if trailing > 0 and peak and peak > 0 and avg_cost and close > avg_cost:
        pnl_pct2 = close / avg_cost - 1.0
        if bool(rules.get("trailing_fixed", False)):
            dd = close / peak - 1.0
            if dd <= -trailing:
                reasons.append(
                    f"峰值回撤 {dd:.1%}（固定移动止损 -{trailing:.0%}，浮盈 {pnl_pct2:.0%}）")
        else:
            dyn_trail = max(0.05, trailing * (1.0 - min(max(pnl_pct2, 0.0), 0.4)))
            dd = close / peak - 1.0
            if dd <= -dyn_trail:
                reasons.append(
                    f"峰值回撤 {dd:.1%}（动态止盈 -{dyn_trail:.0%}，浮盈 {pnl_pct2:.0%}）")
    # 技术止损：跌破均线（当日买入冷却 + 最小持有期 2 交易日；仅均线走平/向上）
    # P0（2026-10-23）：ma_stop_period<=0 = 关闭该规则。此前这里没有门槛判断，
    # 只有调用方在算 MA 时用 period，配置写 0 既不生效也不会报错（静默失效）。
    _ma_p = int(rules.get("ma_stop_period", 20))
    if _ma_p > 0 and not bought_today and days_held >= 2 \
            and ma20 is not None and ma20_prev is not None \
            and close < ma20 and ma20 >= ma20_prev * 0.995:
        reasons.append(f"跌破 MA{_ma_p}（{ma20:.2f}，均线走平/向上）")
    # 事件止损：强利空新闻
    if news_score is not None and news_score <= event_thr:
        reasons.append(f"新闻情绪 {news_score:.2f} 强利空")

    # ---- 高位抛售（进攻型，默认关；P 2026-08-15）----
    # 仅在浮盈时触发（避免"亏损割肉后追高"的反向暴露）；bought_today 冷却防假信号
    _profitable = avg_cost and avg_cost > 0 and close > avg_cost * 1.02
    if not bought_today and _profitable:
        if bool(rules.get("sell_high_rsi", False)) and rsi14 is not None:
            _rsi_thr = float(rules.get("sell_high_rsi_threshold", 75))
            if rsi14 > _rsi_thr:
                reasons.append(f"RSI超买 {rsi14:.0f}>{_rsi_thr:.0f}（高位抛售）")
        if float(rules.get("sell_high_bias", 0) or 0) > 0 and bias_ma20 is not None:
            if bias_ma20 > float(rules["sell_high_bias"]):
                reasons.append(f"乖离率 {bias_ma20:.1%} 超 {float(rules['sell_high_bias']):.0%}（高位抛售）")
        if bool(rules.get("sell_high_mom", False)) \
                and mom5 is not None and mom20 is not None:
            if mom5 < 0 and mom20 > 0.10:
                reasons.append(
                    f"动量衰竭（5日 {mom5:.1%} 转负，20日仍 {mom20:.1%}）（高位抛售）")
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
