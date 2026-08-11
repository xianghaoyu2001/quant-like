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
    """持仓交易日数。P（重写）：优先交易日历精确计数（calendar.count_trade_days）；
    日历不可用时回退 5/7 自然日近似。"""
    if not buy_date:
        return 0
    try:
        from datetime import datetime
        d0 = str(buy_date)[:10]
        d1 = str(today)[:10]
        from aiq.common.calendar import count_trade_days
        n = count_trade_days(d0, d1)
        if n is not None:
            return max(0, n - 1)  # 不含买入当日
        days = (datetime.strptime(d1, "%Y-%m-%d").date()
                - datetime.strptime(d0, "%Y-%m-%d").date()).days
        return int(days * 5 / 7)
    except ValueError:
        return 0


def _ma(bars: pd.DataFrame | None, period: int, offset: int = 0) -> float | None:
    """收盘价 MA(period)（offset=0 取最后一行；offset=1 取前一交易日——趋势方向判定用）。"""
    if bars is None or bars.empty or len(bars) < period + offset:
        return None
    closes = bars["close"].astype(float)
    return float(closes.rolling(period).mean().iloc[-1 - offset])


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
            pnl_pct2 = last / avg_cost - 1.0
            # P（2026-08-05 高位抛售）：动态止盈线——盈利越厚越紧（涨 10% 回撤
            # 10% 才卖=白涨；涨 40% 回撤 5% 就该锁利）。原固定 trailing 在
            # 高波动市场要么被噪声打掉要么回吐一半（历史 0 次触发）
            dyn_trail = max(0.05, trailing * (1.0 - min(max(pnl_pct2, 0.0), 0.4)))
            dd = last / peak - 1.0
            if dd <= -dyn_trail:
                reasons.append(f"峰值回撤 {dd:.1%}（动态止盈 -{dyn_trail:.0%}，浮盈 {pnl_pct2:.0%}）")
        # 技术止损：跌破均线（当日买入冷却 + 最小持有期 2 交易日）
        # P（2026-08-05）：加趋势方向条件——仅当 MA20 走平或向上时跌破才卖；
        # 下跌趋势中价格长期在 MA 下方是常态（暴跌反弹股 688307：83→35 后现价
        # < MA20 是必然），无方向条件的 "现价<MA" 会把抄底持仓误杀（001309 案例）
        if not bought_today and days >= 2 and bars_lookup is not None:
            ma = _ma(bars_lookup.get(sym), ma_period)
            ma_prev = _ma(bars_lookup.get(sym), ma_period, offset=1)
            if ma and last and last < ma and ma_prev is not None \
                    and ma >= ma_prev * 0.995:
                reasons.append(f"跌破 MA{ma_period}（{ma:.2f}，均线走平/向上）")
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


def holding_risk_sell(recs: list[dict], holdings: set[str],
                      threshold: float = 0.25,
                      raw_threshold: float = 0.15) -> list[dict]:
    """持仓风控：ML 相对分垫底的持仓股强制给卖出建议（不依赖 LLM 裁定）。

    双条件（防归一化漂移误杀，8-3 事故修复）：归一化分垫底 AND 原始分绝对低——
    归一化分位随全市场分布漂移（早盘/午盘整体分变化导致 0.998→0.006 假信号），
    原始分稳定（实测 605566 两时点原始分完全一致 0.2529）。
    实盘（stages）与回放（replay）共用本实现（P：防逻辑漂移）。
    """
    out = list(recs)
    for r in out:
        if r["symbol"] in holdings and r["action"] != "sell":
            ml = r.get("ml_score")
            raw = r.get("raw_score")
            if ml is not None and ml < threshold and (raw is None or raw < raw_threshold):
                r["action"] = "sell"
                r["confidence"] = min(r.get("confidence", 0.0), 0.3)
                r["reasons"].append(
                    f"持仓风控：ML 分 {ml:.2f} 垫底且原始分 "
                    + (f"{raw:.3f} 低于 {raw_threshold}" if raw is not None
                       else "低于绝对门槛"))
    return out


def holdings_rebalance_sell(recs: list[dict], ml_scores: dict[str, float],
                            holdings: set[str], top_k: int = 5) -> list[dict]:
    """持仓替换（与回测引擎 TopkDropout 同构——2026-08-11 实盘补缺）。

    回测引擎（backtest.engine）：持仓不在 target(top5) 且分数低于新买最低分
    → 卖出换入新高分（"不卖高买低"）——这是回测收益的核心来源；实盘此前
    只有风控卖出（holding_risk_sell 未接线），满仓后组合锁死 0 换手。

    本函数在决策链之后执行：持仓股（未触发风控卖出）若
    ①不在当日新买候选（top_k）且 ②raw_score < 新买候选最低分 → 转 sell。
    双条件对齐引擎语义——持仓分数仍高于新候选的保留（不无意义换手）。
    """
    if not holdings or not ml_scores:
        return recs
    new_buys = [r for r in recs if r["action"] == "buy"]
    if not new_buys:
        return recs  # 无新买候选——不主动卖（防空仓漂移）
    _min_new = min(float(r.get("raw_score") or 0.0) for r in new_buys)
    buy_syms = {r["symbol"] for r in new_buys}
    out = list(recs)
    for r in out:
        sym = str(r["symbol"]).zfill(6)
        if sym not in holdings or r["action"] == "sell":
            continue
        if sym in buy_syms:
            continue  # 持仓恰是候选——保留
        raw = r.get("raw_score")
        if raw is None or float(raw) >= _min_new:
            continue  # 持仓分仍高于新买最低分——保留（不卖高买低）
        r["action"] = "sell"
        r["confidence"] = min(r.get("confidence", 0.0), 0.4)
        r["reasons"].append(
            f"持仓替换：分 {float(raw):.3f} < 新买最低 {_min_new:.3f}，让位新高分")
    return out


def enforce_portfolio_caps(recs: list[dict], holdings_meta: dict[str, dict],
                           industry_map: dict[str, str] | None,
                           cfg_rules: dict) -> list[dict]:
    """组合层约束：单行业持仓上限（按市值占比）、持仓数上限（超出则抑制新买入）。

    P：max_industry_frac 原实现为"行业已有持仓即禁买"的二值判断，配置的占比
    从未生效；现改为按持仓市值占比（qty×last_price）计算行业仓位，并同步
    扣减本批已放行新买的预估占比（同批多个同行业新买互查）。
    holdings_meta 需含 qty（由调用方 _holdings_meta 提供）。
    """
    rules = cfg_rules or {}
    max_ind = float(rules.get("max_industry_frac", 0.0))
    max_pos = int(rules.get("max_positions", 0))
    if max_ind <= 0 and max_pos <= 0:
        return recs
    n_hold = len(holdings_meta)

    # 行业当前市值占比（qty × last_price，无价格时用 avg_cost 兜底）
    ind_val: dict[str, float] = {}
    total_val = 0.0
    for sym, meta in holdings_meta.items():
        qty = float(meta.get("qty") or 0)
        px = float(meta.get("last_price") or meta.get("avg_cost") or 0)
        v = qty * px
        total_val += v
        if industry_map:
            ind_val[industry_map.get(sym, "未知")] = ind_val.get(industry_map.get(sym, "未知"), 0.0) + v
    total_val = total_val or 1.0
    # 新买预估名义占比（与 signals.position_frac 同量级，用于同批互查）
    nominal = min(max(0.05, max_ind / 3 if max_ind > 0 else 0.05), 0.2)

    # P（2026-08-11 持仓替换）：本批卖出（风控/替换）释放的名额可被新买占用——
    # 原实现满仓即拒（实盘锁死 0 换手）。n_sell 由调用方统计 recs 的 sell。
    n_sell = sum(1 for r in recs if r["action"] == "sell")
    slots = n_hold + n_sell

    out = []
    for r in recs:
        sym = str(r["symbol"]).zfill(6)
        if r["action"] != "buy":
            out.append(r)
            continue
        if max_pos > 0 and slots >= max_pos:
            r["action"] = "hold"
            r["reasons"].append(f"持仓数已达上限 {max_pos}")
            continue
        if max_pos > 0:
            slots += 1
        if max_pos > 0:
            # P（2026-08-05 审计 C12 修复）：批内放行递增——原实现 n_hold 循环外
            # 只算一次，同周期多个候选全部放行（实测 5 旧持仓 + 4 新买 = 9 只
            # 超 max_positions=8）
            n_hold += 1
        if max_ind > 0 and industry_map:
            ind = industry_map.get(sym, "未知")
            cur_share = ind_val.get(ind, 0.0) / total_val
            if cur_share + nominal > max_ind:
                # P（2026-08-07 HuntSignals）：行业否决的买入不得占用持仓名额——
                # 原实现 n_hold 已在前面 +1，被拒后名额污染，同批后续有效买入
                # 会被误拒为"持仓数已达上限"（组合欠配）
                if max_pos > 0:
                    n_hold -= 1
                r["action"] = "hold"
                r["reasons"].append(
                    f"行业 {ind} 仓位 {cur_share:.0%}（+本次预估 {nominal:.0%}）超上限 {max_ind:.0%}")
                continue
            # 本批已放行新买计入行业仓位（同批互查）
            ind_val[ind] = ind_val.get(ind, 0.0) + nominal * total_val
        out.append(r)
    return out


def circuit_breaker_drawdown(store, cfg: dict, today: str, total_asset: float) -> bool:
    """组合熔断判定：历史峰值回撤超阈值 → 当日减半仓（日级去风险动作）。

    阈值取 cfg["risk_rules"]["circuit_breaker_drawdown"]，≤0 关闭。
    峰值 = paper_equity 历史 MAX(total_asset)，WHERE ts<? 排除当日行
    （当日行含本轮未落库快照时峰值会自我抬高，阈值失去意义）。
    无历史峰值（空库/未启动）不触发。
    """
    thr = float((cfg.get("risk_rules") or {}).get("circuit_breaker_drawdown", 0.0))
    if thr <= 0:
        return False
    row = store.query_one(
        "SELECT MAX(total_asset) AS peak FROM paper_equity WHERE ts<?", (today,))
    peak = float(row["peak"]) if row and row["peak"] is not None else 0.0
    if peak <= 0:
        return False
    return (peak - total_asset) / peak > thr
