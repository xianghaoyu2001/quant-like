"""持仓生命周期规则（P0-4）——纯规则层，不依赖模型。

卖出不应只由信号触发：连续持有、技术破位、峰值回撤、事件利空都应有
兜底退出机制。本模块在信号聚合后对持仓股追加卖出建议，全部规则可配置
（config.yaml → risk_rules）。
P（2026-08-16 清理）：删除 holding_risk_sell——否决制重构后被
holdings_rebalance_sell（TopkDropout 替换，"不卖高买低"）取代，生产零
调用点（11 个 stage 仅残留死 import）。8-3 双条件守卫的历史教训保留在
test_regime_controls 的分布平移稳定性测试中。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from aiq.ml.registry import current_data_version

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


def _tech_asof(bars: pd.DataFrame | None) -> tuple[float | None, float | None, float | None, float | None]:
    """as-of 技术指标（RSI14/乖离率/动量）——与回测引擎 _tech_asof 同口径。

    P（2026-08-15 高位抛售）：只用 <=今日 的 bars（调用方传入 as-of 视图），
    供进攻型退出规则（默认关，见 config risk_rules.sell_high_*）。
    返回 (rsi14, bias_ma20, mom5, mom20)。
    """
    if bars is None or bars.empty or len(bars) < 21:
        return None, None, None, None
    closes = bars["close"].astype(float)
    mom5 = float(closes.iloc[-1] / closes.iloc[-6] - 1) if len(closes) > 5 else None
    mom20 = float(closes.iloc[-1] / closes.iloc[-21] - 1) if len(closes) > 20 else None
    ma20 = float(closes.rolling(20).mean().iloc[-1]) if len(closes) >= 20 else None
    bias = (float(closes.iloc[-1]) / ma20 - 1.0) if ma20 and ma20 > 0 else None
    rsi14 = None
    if len(closes) > 15:
        delta = closes.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain.iloc[-1] / loss.iloc[-1] if loss.iloc[-1] > 0 else None
        rsi14 = float(100 - 100 / (1 + rs)) if rs is not None else 100.0
    return rsi14, bias, mom5, mom20


def _sigma_daily_map(bars_lookup: dict[str, pd.DataFrame] | None,
                     symbols, rules: dict) -> dict[str, float | None]:
    """{symbol: σ_daily}（bars 现算；缺数据/样本不足 → None）。"""
    from aiq.portfolio.rules import sigma_daily_from_bars

    win = int((rules or {}).get("sigma_window_days", 60) or 60)
    out: dict[str, float | None] = {}
    for s in symbols:
        sym = str(s).zfill(6)
        out[sym] = sigma_daily_from_bars((bars_lookup or {}).get(sym), win)
    return out


def holdings_sigma_h(bars_lookup: dict[str, pd.DataFrame] | None,
                     symbols, rules: dict) -> dict[str, float | None]:
    """持有期波动 σ_h = σ_daily·√h 的**共用入口**（实盘风控 / 回测钩子）。

    T1（2026-10-23 波动率归一化）：σ **由 bars 现算**（60 日收益标准差），
    不依赖特征列 `f_volatility_20`——该列在实盘可能因门槛/版本被剔除，风控
    不能因此静默失效。
    bars_lookup: {symbol: as-of 日线}。**调用方必须截断到决策日**（含未来 bar
    会把 σ 低估）；本函数只做排序兜底，救不了未来数据。
    rules: config risk_rules 段（sigma_window_days=60、stop_sigma_horizon=20）。
    缺数据/样本不足 → 该只返回 None（调用方回退固定百分比止损）。
    """
    from aiq.portfolio.rules import sigma_horizon

    rules = rules or {}
    horizon = int(rules.get("stop_sigma_horizon", 20) or 20)
    return {s: sigma_horizon(sd, horizon)
            for s, sd in _sigma_daily_map(bars_lookup, symbols, rules).items()}


def holdings_sigma_ann(bars_lookup: dict[str, pd.DataFrame] | None,
                       symbols, rules: dict) -> dict[str, float | None]:
    """年化波动 σ_ann = σ_daily·√252（等风险仓位归一化用，见 portfolio.rules 的
    sigma_position_fracs）。同样由 bars 现算，不依赖特征列。"""
    return {s: (sd * (252 ** 0.5) if sd else None)
            for s, sd in _sigma_daily_map(bars_lookup, symbols, rules).items()}


def sigma_sizing_fracs(bars_lookup: dict[str, pd.DataFrame] | None,
                       symbols, base_frac: float, rules: dict) -> dict[str, float]:
    """仓位 ∝1/σ 的一体化入口：{symbol: position_frac}（默认关闭 → base_frac）。

    接线点（调用方，如 AggregateStage 计算 target_qty 之前）：
        fracs = sigma_sizing_fracs(bars_map, buy_syms, position_frac, rules_cfg)
        tq = round_buy_qty(sym, capital * fracs.get(sym, position_frac) / price)
    rules.position_risk_target<=0 时返回全 base_frac（与旧行为逐字一致）。
    """
    from aiq.portfolio.rules import sigma_position_fracs

    ann = holdings_sigma_ann(bars_lookup, symbols, rules)
    return sigma_position_fracs(ann, base_frac, rules or {})


def apply_risk_rules(recs: list[dict], holdings_meta: dict[str, dict],
                     bars_lookup: dict[str, pd.DataFrame] | None,
                     news_scores: dict[str, float],
                     cfg_rules: dict, today: str) -> list[dict]:
    """对持仓股应用退出规则，返回更新后的推荐列表。

    recs: combine() 输出（含 symbol/action/confidence/reasons）。
    holdings_meta: {symbol: {buy_date, avg_cost, last_price, peak_price}}。
    bars_lookup: {symbol: as-of 日线}（技术止损/σ 止损用；缺省跳过 MA 规则、
    σ 止损回退固定百分比）。
    news_scores: {symbol: 当日新闻情绪 [-1,1]}（事件止损用）。
    cfg_rules: config.yaml → risk_rules 段。

    T1：`risk_rules.stop_loss_sigma>0` 时成本止损线改为 k·σ_h（σ_h 由 bars 现算，
    见 holdings_sigma_h）；默认 0 = 走原固定 stop_loss_pct，行为逐字不变。
    """
    rules = cfg_rules or {}
    if not rules.get("enabled", True):
        return recs
    ma_period = int(rules.get("ma_stop_period", 20))
    stop_sigma_k = float(rules.get("stop_loss_sigma", 0.0) or 0.0)
    # σ 只对持仓股算（候选股不参与退出规则）；关闭时不产生任何开销
    sigmas: dict[str, float | None] = {}
    if stop_sigma_k > 0 and holdings_meta:
        sigmas = holdings_sigma_h(bars_lookup, list(holdings_meta), rules)
        _missing = [s for s, v in sigmas.items() if not v]
        if _missing:
            logger.warning(
                "σ 止损已开启但 %d 只持仓 σ 不可用（%s）→ 回退固定 stop_loss_pct=%.0f%%",
                len(_missing), ",".join(_missing[:5]), float(rules.get("stop_loss_pct", 0)) * 100)

    from aiq.portfolio.rules import exit_reasons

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
        days = compute_hold_days(meta.get("buy_date"), today)
        avg_cost = meta.get("avg_cost")
        last = meta.get("last_price") or meta.get("last_close")
        peak = meta.get("peak_price")
        # P（2026-08-12 Portfolio 层重写）：退出规则单一实现 =
        # aiq.portfolio.rules.exit_reasons（此前与 backtest.engine 风控钩子
        # 语义分叉 6 处）
        ma = ma_prev = None
        # P0（2026-10-23）：ma_stop_period<=0 = **关闭均线止损**（实测这是主要收益
        # 破坏源：触发 73%/44% 的退出，把中位收益从 5.04% 砍到 1.79%、胜率 66%→57%，
        # 配对 t=−3.06/−3.58）。关闭时必须真正跳过，否则 rolling(0) 会抛错/静默失效。
        if ma_period > 0 and not bought_today and days >= 2 and bars_lookup is not None:
            ma = _ma(bars_lookup.get(sym), ma_period)
            ma_prev = _ma(bars_lookup.get(sym), ma_period, offset=1)
        # P（2026-08-15 高位抛售）：as-of 技术指标传入 exit_reasons（默认关）
        _rsi, _bias, _m5, _m20 = _tech_asof(bars_lookup.get(sym)) \
            if bars_lookup is not None else (None, None, None, None)
        reasons = exit_reasons(
            close=float(last) if last else 0.0,
            avg_cost=float(avg_cost) if avg_cost else None,
            peak=float(peak) if peak else None,
            days_held=days, bought_today=bought_today,
            ma20=ma, ma20_prev=ma_prev,
            news_score=news_scores.get(sym), rules=rules,
            rsi14=_rsi, bias_ma20=_bias, mom5=_m5, mom20=_m20,
            sigma_h=sigmas.get(sym))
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


def rebalance_due(store, now, every: int, profile: str | None = None) -> bool:
    """距上次持仓替换是否已达 every 个交易日（对齐回测 rebalance_every 语义）。

    P（2026-09-10 换仓收敛）：实盘原为"每个周期（30 分钟）都可替换、每天至少
    一次"，与回测 label_h=20 日的调仓周期结构性错配——模型预测的是 20 日收益，
    分数却每 30 分钟刷新一次并据此换仓，日内噪声被当信号。回测实证（生产库
    两窗口：近 1 年 / 近 2 年）：每日换仓 -19.7%，20 交易日 +11.3%（唯一两窗
    口均为正的频率）。本函数把实盘收敛到与回测同一周期。
    every<=1 → 每个周期都可换（旧行为）；store/now 缺失时放行（降级不阻断）。
    """
    if every <= 1 or store is None or now is None:
        return True
    try:
        # 2026-10-26 复核 P1-6：按 profile 隔离调仓时钟。
        # 旧实现查全表，A 轨产生"持仓替换"信号会推进 B 轨的 20 日间隔判断
        # （两轨共享同一 store）。
        if profile:
            row = store.query_one(
                "SELECT MAX(ts) m FROM signal "
                "WHERE reasons LIKE '%持仓替换%' AND profile=?", (profile,))
        else:
            row = store.query_one(
                "SELECT MAX(ts) m FROM signal WHERE reasons LIKE '%持仓替换%'")
        last = str((row or {}).get("m") or "")[:10]
    except Exception:  # noqa: BLE001
        return True
    if not last:
        return True  # 从未替换过 → 首个周期即建仓期换仓
    today = now.strftime("%Y-%m-%d") if hasattr(now, "strftime") else str(now)[:10]
    if last >= today:
        return False  # 今日已替换
    from aiq.common.calendar import count_trade_days
    n = count_trade_days(last, today)
    if n is None:  # 日历不可用 → 自然日近似
        n = (pd.Timestamp(today) - pd.Timestamp(last)).days + 1
    # count_trade_days 含两端 → 已过交易日 = n - 1
    return (n - 1) >= every


def holdings_rebalance_sell(recs: list[dict], ml_scores: dict[str, float],
                            holdings: set[str], top_k: int = 5,
                            max_drop: int = 0,
                            bought_today: set[str] | None = None) -> list[dict]:
    """持仓替换（与回测引擎 TopkDropout 同构——2026-08-11 实盘补缺）。

    回测引擎（backtest.engine）：持仓不在 target(top5) 且分数低于新买最低分
    → 卖出换入新高分（"不卖高买低"）——这是回测收益的核心来源；实盘此前
    只有风控卖出（holding_risk_sell 未接线），满仓后组合锁死 0 换手。

    本函数在决策链之后执行：持仓股（未触发风控卖出）若
    ①不在当日目标集（top_k）且 ②raw_score < 目标集最低分 → 转 sell。
    双条件对齐引擎语义——持仓分数仍高于新候选的保留（不无意义换手）。

    P0-2（2026-10-22 审计 D 满仓死锁）：**已删除"无新买候选即 return"的早退**。
    满仓时 combine 的 top-K 恰好全是已持仓 → 上游"已持仓，不加仓"把它们降级
    hold → new_buys 恒空 → 原实现直接返回、永不替换 → 下周期完全重复（生产
    实证末 6 周期买入 0）。现改为：无新买候选时用**全市场原始分（ml_scores）
    的前 top_k** 重建目标集再比较，持仓不在目标集且分数低于目标集最低分 →
    让位卖出（max_drop > 0 时受其上限约束；生产建议配 max_drop=1~2 防一次性
    清仓——max_drop=0 表示不限，此分支可能一个周期清掉全部低分持仓）。
    频率门由上游 rebalance_due（signals.rebalance_every_days，默认 20 交易日
    一次）负责——**此处不得再加频率门**，否则两条门叠加又回到永不替换。

    max_drop: 单次最多替换的持仓数（qlib TopkDropout 换手上限，0=不限）——
    与回测引擎 backtest.max_drop 同源；>0 时只卖分数最低的 max_drop 只。
    """
    if not holdings or not ml_scores:
        return recs
    _hold = {str(s).zfill(6) for s in holdings}
    new_buys = [r for r in recs if r["action"] == "buy"]
    # ---- P0-2：目标集 = 本批新买候选；为空则回退全市场原始分前 top_k ----
    target_syms: set[str] = set()
    goal_scores: list[float] = []
    if new_buys:
        for r in new_buys:
            target_syms.add(str(r["symbol"]).zfill(6))
            # P（2026-08-12 ReviewPredictPath P1）：去 NaN——min() 对 NaN 顺序
            # 相关，首元素 NaN 时阈值恒 NaN → 全部持仓被误判"低于新买"→批量清仓
            try:
                _v = float(r.get("raw_score"))
            except (TypeError, ValueError):
                continue
            if _v == _v:
                goal_scores.append(_v)
    else:
        _scored: list[tuple[str, float]] = []
        for _s, _v in ml_scores.items():
            try:
                _f = float(_v)
            except (TypeError, ValueError):
                continue
            if _f == _f:
                _scored.append((str(_s).zfill(6), _f))
        _scored.sort(key=lambda kv: -kv[1])
        for _s, _f in _scored[:max(1, int(top_k))]:
            target_syms.add(_s)
            goal_scores.append(_f)
    if not goal_scores:
        return recs
    _min_goal = min(goal_scores)
    out = list(recs)
    # 先收集符合"让位新高分"条件的持仓（含分数），再按换手上限截断——
    # 与回测引擎一致（method_sell=bottom：只卖分数最低的 max_drop 只）
    _cands: list[tuple[float, dict]] = []
    for r in out:
        sym = str(r["symbol"]).zfill(6)
        if sym not in _hold or r["action"] == "sell":
            continue
        # 2026-10-27（审计 P1）：**当日买入的持仓不得在同日生成"替换卖出"**。
        # A 股 T+1 使该卖出必然无法成交（生产实证 2026-10-27 09:35 买入 601952、
        # 12:14 生成持仓替换卖出、paper_trade 无对应成交、收盘仍持仓），
        # 只会污染推荐流并触发无效推送/告警。
        if bought_today and sym in bought_today:
            continue
        if sym in target_syms:
            continue  # 持仓恰在目标集——保留
        raw = r.get("raw_score")
        if raw is None or float(raw) >= _min_goal:
            continue  # 持仓分仍高于目标集最低分——保留（不卖高买低）
        _cands.append((float(raw), r))
    if max_drop > 0 and len(_cands) > max_drop:
        _cands.sort(key=lambda x: x[0])          # 先卖分数最低的
        _cands = _cands[:max_drop]
    for _raw, r in _cands:
        r["action"] = "sell"
        r["confidence"] = min(r.get("confidence", 0.0), 0.4)
        r["reasons"].append(
            f"持仓替换：分 {_raw:.3f} < 目标集最低 {_min_goal:.3f}，让位新高分")
    return out


def enforce_portfolio_caps(recs: list[dict], holdings_meta: dict[str, dict],
                           industry_map: dict[str, str] | None,
                           cfg_rules: dict,
                           position_frac: float | None = None,
                           account_capital: float | None = None) -> list[dict]:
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
    # 2026-10-26 复核 P1-5 收口：分母从"已投资持仓市值"改为**账户权益**
    # （现金 + 持仓，实盘用 paper.initial_capital 作为当期权益基准，与
    # effective_sizing 计算目标金额的口径一致）。
    #
    # 旧口径的问题：空仓时 total_val≈0 → 分母兜底成 1.0 元 → 任何行业都
    # "看起来占比无限小"；有持仓时又因不含现金而系统性**高估**行业占比。
    # 两种偏差都会让 max_industry_frac 判错方向。
    _equity = float(account_capital) if (account_capital and account_capital > 0) \
        else total_val
    total_val = _equity or 1.0
    # 新买预估占比（用于同批互查）。
    # 2026-10-26 审计 P1-5 修复：旧实现用 `max_ind/3` 启发式（max_ind=0.25 → 8.3%），
    # 而真实每笔仓位是 position_frac（实测 25%）。于是"同行业两笔各 25%"只被当成
    # 8.3%+8.3%=16.6% < 25% → **两笔同时放行**，实际暴露 50%，行业上限形同虚设。
    # 现优先用调用方传入的真实 position_frac；未传时回退旧启发式（回放等旧路径）。
    if position_frac is not None and position_frac > 0:
        nominal = float(position_frac)
    else:
        nominal = min(max(0.05, max_ind / 3 if max_ind > 0 else 0.05), 0.2)

    # P（2026-08-11 持仓替换）：本批卖出（风控/替换）释放的名额可被新买占用——
    # 原实现满仓即拒（实盘锁死 0 换手）。
    # P0-1（2026-10-22 审计 D）：**名额记账方向修正**——原为 n_hold + n_sell
    # （待卖出仓位被当成仍占用名额），与上方注释语义相反：满仓 8 只 + 卖出 1 只
    # → 9 >= 8 → 0 买入，换仓链路的买入腿永久断裂（生产 21 个周期同周期有卖出
    # 仍拒买 35 只候选）。卖出释放名额 → slots = max(0, n_hold - n_sell)。
    # 与 aiq.portfolio.rules.free_slots(n_hold, n_sell, max_pos) 同语义（对齐）。
    # n_sell 只统计"卖出的是真实持仓"（非持仓标的的 sell 不释放名额）。
    _sell_syms = {str(r["symbol"]).zfill(6) for r in recs
                  if r["action"] == "sell"}
    _held_syms = {str(s).zfill(6) for s in holdings_meta}
    n_sell = len(_sell_syms & _held_syms) if _held_syms else len(_sell_syms)
    slots = max(0, n_hold - n_sell)

    out = []
    for r in recs:
        sym = str(r["symbol"]).zfill(6)
        if r["action"] != "buy":
            out.append(r)
            continue
        if max_pos > 0 and slots >= max_pos:
            # P（2026-08-26 修复）：此处原为裸 continue——转 hold 后未 append 回
            # out 列表,候选连同"持仓数已达上限"理由一起从 signal 表蒸发,
            # 盘中 recs=0 无法归因(18:02 轮实证:combine 2293 -> 落库 2291)。
            r["action"] = "hold"
            r["is_candidate"] = False
            r["reasons"].append(f"持仓数已达上限 {max_pos}")
            out.append(r)
            continue
        if max_pos > 0:
            # P（2026-08-05 审计 C12 修复）：名额必须在循环内累加——原实现
            # 循环外只算一次持仓数，同周期多个候选全部放行（实测 5 旧持仓 +
            # 4 新买 = 9 只 > max_positions=8）。slots 是唯一的名额计数器。
            slots += 1
        if max_ind > 0 and industry_map:
            ind = industry_map.get(sym, "未知")
            cur_share = ind_val.get(ind, 0.0) / total_val
            if cur_share + nominal > max_ind:
                # P（2026-08-07 HuntSignals）：行业否决的买入不得占用名额——
                # 被拒后把刚占用的名额退回，否则同批后续有效买入会被误拒为
                # "持仓数已达上限"（组合欠配）
                if max_pos > 0:
                    slots -= 1
                r["action"] = "hold"
                r["reasons"].append(
                    f"行业 {ind} 仓位 {cur_share:.0%}（+本次预估 {nominal:.0%}）超上限 {max_ind:.0%}")
                # P2-14（2026-10-25 审查）：**先落 out 再 continue**。
                # 旧实现直接 continue，被否决的候选连同理由从 signal 表蒸发——
                # 与 2026-08-26 已修的 max_pos 分支同类缺陷（当时只修了满仓分支）。
                out.append(r)
                continue
            # 本批已放行新买计入行业仓位（同批互查）
            ind_val[ind] = ind_val.get(ind, 0.0) + nominal * total_val
        out.append(r)
    return out


def enforce_topk_industry_cap(recs: list[dict], industry_map: dict | None,
                              max_per: int = 2, top_k: int = 5) -> list[dict]:
    """P（2026-08-24 行业分散）：TOP-K buy 的行业硬配额。

    背景：f_industry_code 17% gain 使模型 TOP5 全挤同一行业（当日实证：通信
    设备 33/33 全 89%+），组合波动被单一行业贝塔主导。binary 概率密集（0.95+）
    下"显著更高才豁免"的边际无意义 → 硬配额：每行业最多 max_per 只 buy；
    超配额降级 hold 并注明原因。

    P0-4（2026-10-22 审计 D）：**已删除"名额不满 → 从 hold 候补升格补位"整块**。
    补位只看行业配额，不看该候选是被哪一层 kill 的——它把趋势过滤 / 利空硬过滤
    （立案调查等）/ LLM 高确信否决 / 弱市超跌 / 24h 冷却 / 低宽度平滑 / 持仓上限
    全部复活（生产实证 25 条补位里 23 条补位前已被上游 kill：600363 带立案调查
    + LLM sell/0.9 + 超跌 -31% 仍被买入；持仓被顶到 11 只 > 上限 8）。
    行业分散是"少买"的理由而不是"买次优"的理由 → 配额不足就少买（保守正确）。
    **本函数不得再改任何 rec 的 action 为 buy**（只允许 buy → hold 单向降级）。
    top_k 参数保留仅为签名兼容（已不再驱动任何补位）。
    """
    if industry_map is None or max_per <= 0:
        return recs
    buys = [r for r in recs if r.get("action") == "buy"]
    if len(buys) <= 1:
        return recs
    buys.sort(key=lambda r: -float(r.get("final_score") or 0))
    cnt: dict[str, int] = {}
    overflow: list[dict] = []
    for r in buys:
        ind = industry_map.get(str(r["symbol"]), "未知")
        if cnt.get(ind, 0) < max_per:
            cnt[ind] = cnt.get(ind, 0) + 1
        else:
            overflow.append(r)
    for r in overflow:
        _ind = industry_map.get(str(r["symbol"]), "未知")
        r["action"] = "hold"
        r["is_candidate"] = False
        r["reasons"] = list(r.get("reasons") or []) + \
            [f"行业分散：{_ind} TOP-K 配额 {max_per} 已满"]
    return recs


def check_industry_drift(store, recs: list[dict], industry_map: dict | None,
                         now, top_k: int = 5,
                         underperform_gap: float = -0.05,
                         cfg: dict | None = None) -> None:
    """P（2026-08-24 行业偏离监控）：模型 TOP-K 主导行业 vs 市场实际强势行业。

    主线切换早期烟雾报警：模型 TOP-K 中占比 ≥40% 的"主导行业"，若其近 20 日
    实际等权涨幅落后市场中位 5pt+ → 告警落库（alert_log kind=industry_drift）。
    场景：行业编码 17% gain 的模型在主线切换后会持续给旧主线高分——此告警
    提示"模型行业偏好与市场脱节"，建议加速重训。异常静默（监控不阻断周期）。
    """
    try:
        buys = [r for r in recs if r.get("action") == "buy"]
        if not buys or not industry_map:
            return
        from collections import Counter
        inds = [industry_map.get(str(r["symbol"]), "未知") for r in buys]
        dom_ind, dom_n = Counter(inds).most_common(1)[0]
        if dom_n < max(2, int(len(buys) * 0.4)):
            return
        row = store.query_one("""
            WITH px AS (
                SELECT symbol, trade_date, close,
                       ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY trade_date DESC) AS rn
                FROM daily_bar
                WHERE trade_date >= date('now', '-45 days') AND close > 0
                  AND data_version = :dv
            ),
            ret AS (
                SELECT symbol,
                       (MAX(CASE WHEN rn=1 THEN close END) * 1.0
                        / MAX(CASE WHEN rn=21 THEN close END) - 1) AS r20
                FROM px WHERE rn <= 21 GROUP BY symbol HAVING COUNT(*) = 21
            )
            SELECT
              AVG(CASE WHEN i.industry = :ind THEN r.r20 END) AS dom_ret,
              (SELECT r20 FROM ret r2 JOIN instrument i2 ON r2.symbol = i2.symbol
               WHERE i2.industry IS NOT NULL ORDER BY r2.r20
               LIMIT 1 OFFSET (SELECT COUNT(*)/2 FROM ret r3
                               JOIN instrument i3 ON r3.symbol = i3.symbol
                               WHERE i3.industry IS NOT NULL)) AS med_ret
            FROM ret r JOIN instrument i ON r.symbol = i.symbol
            WHERE i.industry = :ind""",
            # dv 必须传：daily_bar 主键含 data_version，不过滤会让
            # ROW_NUMBER 的 21 日窗口被 v1/v2 重复行压缩成约 10 个交易日。
            {"ind": dom_ind, "dv": current_data_version()})
        if not row or row["dom_ret"] is None or row["med_ret"] is None:
            return
        gap = row["dom_ret"] - row["med_ret"]
        if gap <= underperform_gap:
            _today = (now.date().isoformat() if hasattr(now, "date") else str(now)[:10])
            # 当天去重：同一告警每日最多一条（30 分钟周期不重复轰炸）
            _dup = store.query_one(
                "SELECT id FROM alert_log WHERE kind='industry_drift' AND ts>=?",
                (f"{_today}T00:00:00",))
            if _dup:
                return
            _msg = (f"模型主导行业「{dom_ind}」近20日 {row['dom_ret']:+.1%}，落后市场"
                    f"中位 {row['med_ret']:+.1%}（差距 {gap:+.1%}）——主线可能切换，"
                    f"建议加速重训")
            store.execute(
                "INSERT INTO alert_log(ts, kind, symbol, title, text, status) "
                "VALUES(?,?,?,?,?,?)",
                (_today, "industry_drift", "-", "行业偏离告警", _msg, "open"))
            try:
                from aiq.notify.notifier import push_with_fallback
                # P2-24：传 cfg，否则仍会先试失效的微信通道
                push_with_fallback(store, "⚠ 行业偏离告警", _msg, cfg=cfg)
            except Exception as _pe:  # noqa: BLE001
                logger.warning("行业偏离告警推送失败（已落库）: %s", _pe)
            logger.warning("行业偏离告警：%s 近20日 %+.1f%% vs 市场中位 %+.1f%%",
                           dom_ind, row["dom_ret"] * 100, row["med_ret"] * 100)
    except Exception as e:  # noqa: BLE001
        logger.warning("行业偏离监控失败（跳过）: %s", e)


def circuit_breaker_drawdown(store, cfg: dict, today: str, total_asset: float,
                             profile: str | None = None) -> bool:
    """组合熔断判定：历史峰值回撤超阈值 → 当日减半仓（日级去风险动作）。

    阈值取 cfg["risk_rules"]["circuit_breaker_drawdown"]，≤0 关闭。
    峰值 = paper_equity 历史 MAX(total_asset)，WHERE ts<? 排除当日行
    （当日行含本轮未落库快照时峰值会自我抬高，阈值失去意义）。
    无历史峰值（空库/未启动）不触发。
    """
    thr = float((cfg.get("risk_rules") or {}).get("circuit_breaker_drawdown", 0.0))
    if thr <= 0:
        return False
    # P2-16（2026-10-25 审查）：**峰值必须按轨**。旧实现不分 profile，
    # 三轨并存时 legacy 峰值 1,000,000 / main 699,897 / star 300,000 混在一起取 MAX
    # → star 轨会被判成"相对 legacy 峰值回撤 70%"，一旦该阈值被启用就每日减半磨光。
    # 注：当前该函数在生产路径**无调用方**（仅测试），此修属再启用前置条件。
    if profile:
        row = store.query_one(
            "SELECT MAX(total_asset) AS peak FROM paper_equity "
            "WHERE ts<? AND profile=?", (today, profile))
    else:
        row = store.query_one(
            "SELECT MAX(total_asset) AS peak FROM paper_equity WHERE ts<?", (today,))
    peak = float(row["peak"]) if row and row["peak"] is not None else 0.0
    if peak <= 0:
        return False
    return (peak - total_asset) / peak > thr
