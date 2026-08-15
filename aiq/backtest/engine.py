"""事件驱动回测引擎。

成交时序（防未来函数）：
  - T 收盘：根据 T 及之前的数据生成目标组合（信号/评分）。
  - T+1 开盘：按 T+1 的开盘价、涨跌停、停牌状态撮合。
  - 每日收盘：按收盘价标记市值，记录净值曲线。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from aiq.backtest.broker import BarInfo, BrokerAccount, BrokerConfig
from aiq.backtest.metrics import compute_metrics

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    run_id: str
    equity_curve: list[float]
    dates: list[str]
    trades: list[dict]
    positions_by_date: list[dict]
    metrics: dict
    benchmark_curve: list[float] | None = None


def _top_k_weights(candidates: list[tuple[str, float]], k: int,
                   min_score: float | None = None,
                   weight_power: float = 2.0) -> dict[str, float]:
    """评分加权选取前 k 的标的（P：等权 → 分数加权——组合优化：高分股更高权重）。

    candidates: [(symbol, score)]。权重 ∝ max(score-0.5, 0)^weight_power
    （0.5 为中性分；weight_power=0 → 等权；1 → 线性；2 → 凸加权），再归一化。
    """
    ranked = sorted(candidates, key=lambda x: x[1], reverse=True)
    if min_score is not None:
        ranked = [c for c in ranked if c[1] >= min_score]
    picked = ranked[:k]
    if not picked:
        return {}
    # P（审查 P2 修复）：NaN/inf 分数防护（NaN 经 max 透传→权重全 NaN→回测崩溃）
    scores = np.array([float(s) if np.isfinite(s) else -np.inf for _, s in picked])
    scores = np.maximum(scores, 0.0)
    if weight_power <= 0:
        wts = np.ones(len(picked))
    else:
        wts = np.maximum(scores - 0.5, 0.0) ** weight_power + 1e-6
    wts = wts / wts.sum()
    return {c[0]: float(w) for c, w in zip(picked, wts)}


def _closes_by_date(positions: dict, bars_lookup: dict[str, pd.DataFrame],
                    date: str) -> dict[str, float]:
    """按日期取持仓股收盘价（用于净值标记）。"""
    out = {}
    for sym in positions:
        df = bars_lookup.get(sym)
        if df is None or df.empty:
            continue
        m = df["trade_date"].map(
            lambda v: (pd.Timestamp(v).strftime("%Y-%m-%d")
                       if not pd.isna(pd.Timestamp(v)) else str(v))) == date
        if m.any():
            out[sym] = float(df.loc[m, "close"].iloc[0])
    return out


def _ma(bars: pd.DataFrame | None, period: int, offset: int = 0) -> float | None:
    """收盘价 MA(period)（与实盘 risk_rules._ma 同语义——风控钩子用）。"""
    if bars is None or bars.empty or len(bars) < period + offset:
        return None
    closes = bars["close"].astype(float)
    return float(closes.rolling(period).mean().iloc[-1 - offset])


def run_backtest(cfg: dict, signals: dict[str, list[tuple[str, float]]],
                 bars_lookup: dict[str, pd.DataFrame],
                 benchmark: pd.DataFrame | None = None,
                 top_k: int = 5, min_score: float | None = None,
                 run_id: str = "bt", max_position: float = 0.3,
                 trade_dates: list[str] | None = None,
                 target_provider=None, rebalance_threshold: float = 0.05,
                 news_by_date: dict[str, dict] | None = None) -> BacktestResult:
    """signals: {date: [(symbol, score), ...]}（日期按升序处理）。
    bars_lookup: {symbol: DataFrame(trade_date, open, close, high, low, limit_up, limit_down, suspended)}
    target_provider: 可选 Callable[[date], {symbol: weight}]，提供每日目标权重（RL 回测用）；
        缺省时按 signals 等权 top-k 计算。target 与当前持仓市值差额超过
        rebalance_threshold（占总资产比例）才调仓。
    """
    _bt = cfg.get("backtest", cfg)  # P（审查修复）：兼容完整 cfg 或 backtest 段
    broker = BrokerAccount(BrokerConfig(**{k: _bt[k] for k in
                                           ("initial_capital", "commission_rate", "min_commission",
                                            "stamp_tax_rate", "transfer_fee_rate", "slippage")}))
    decision_dates = sorted(signals.keys())

    def _dstr(v) -> str:
        """trade_date 统一 YYYY-MM-DD（datetime64.astype(str) 带 00:00:00——
        与 signals 日期不匹配会导致 0 成交（2026-08-11 扫描事故）。"""
        t = pd.Timestamp(v)
        return t.strftime("%Y-%m-%d") if not pd.isna(t) else str(v)

    bar_frames: dict[str, dict[str, dict]] = {}
    for sym, df in bars_lookup.items():
        if df is None or df.empty:
            continue
        df = df.copy()
        df["trade_date"] = df["trade_date"].map(_dstr)
        bar_frames[sym] = df.set_index("trade_date").to_dict("index")

    def _bar(symbol: str, date: str) -> BarInfo:
        b = bar_frames.get(symbol, {}).get(date)
        if not b:
            return BarInfo(open=np.nan, suspended=True)
        return BarInfo(open=float(b.get("open") or b.get("close")),
                       limit_up=float(b["limit_up"]) if pd.notna(b.get("limit_up")) else None,
                       limit_down=float(b["limit_down"]) if pd.notna(b.get("limit_down")) else None,
                       suspended=bool(b.get("suspended", False)))

    equity_curve: list[float] = []
    dates_out: list[str] = []
    all_trades: list[dict] = []
    pos_snapshots: list[dict] = []
    # P（2026-08-09 风控钩子，回测-实盘同构）：时间/成本/移动止盈/MA/事件卖出——
    # 实盘由 apply_risk_rules 触发（stages 层），回测在此维护峰值/买入日/持有天数
    rr = cfg.get("risk_rules") or _bt.get("risk_rules", {}) or {}
    rr_enabled = bool(rr.get("enabled", True))
    _time_stop = int(rr.get("time_stop_days", 15))
    _stop_loss = float(rr.get("stop_loss_pct", 0.08))
    _trail = float(rr.get("trailing_stop_pct", 0.10))
    _ma_period = int(rr.get("ma_stop_period", 20))
    _event_thr = float(rr.get("event_sell_threshold", -0.4))
    _max_positions = int(rr.get("max_positions", 0)) if rr_enabled else 0
    peaks: dict[str, float] = {}
    buy_dates: dict[str, str] = {}
    days_held: dict[str, int] = {}
    pending_sells: dict[str, str] = {}  # P（审查修复）：风控触发→次日开盘成交
    pending_next_sells: dict[str, str] = {}  # 当日收盘新触发，下一交易日开盘由循环开头处理

    # P（审查 P1-2 修复）：as-of 收盘序列（风控 MA 用——按 date 截断，防未来函数）
    _close_seqs: dict[str, pd.Series] = {}
    for _s, _df in bars_lookup.items():
        if _df is None or _df.empty:
            continue
        _t = _df.sort_values("trade_date")
        _close_seqs[_s] = pd.Series(_t["close"].astype(float).to_numpy(),
                                    index=_t["trade_date"].map(_dstr).to_numpy())

    def _ma_asof(seq: pd.Series | None, d: str, period: int, offset: int = 0):
        """as-of MA（含当日）——seq 索引为 trade_date 字符串，按字典序切片≤d。"""
        if seq is None or seq.empty:
            return None
        _idx = seq.index
        # trade_date 为 YYYY-MM-DD 定宽字符串，字典序=时间序
        _asof = seq.loc[(_idx <= d) & (seq.index.notna())]
        _v = _asof.rolling(period).mean()
        if offset:
            return float(_v.iloc[-1 - offset]) if len(_v) > offset else None
        return float(_v.iloc[-1]) if len(_v) else None

    # P（2026-08-15 高位抛售）：as-of 技术指标（RSI14/乖离率/动量），供进攻型退出。
    def _tech_asof(seq: pd.Series | None, d: str):
        """返回 (rsi14, bias_ma20, mom5, mom20)——全部只用 <=d 的数据（as-of）。"""
        if seq is None or seq.empty:
            return None, None, None, None
        _idx = seq.index
        _asof = seq.loc[(_idx <= d) & (seq.index.notna())]
        if len(_asof) < 21:
            return None, None, None, None
        closes = _asof.astype(float)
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
    # 决策日 → 执行日映射（T 信号，T+1 首个交易日成交；末日无执行日则不成交）
    if trade_dates is None:
        all_dates: set[str] = set()
        for df in bars_lookup.values():
            if df is not None and not df.empty:
                all_dates.update(df["trade_date"].map(_dstr))
        trade_dates = sorted(all_dates)
    # P（2026-08-04 审计 B#5/#6）：主循环按交易日推进——每个交易日都估值标记净值
    # （旧实现只在决策执行日标记 → 曲线稀疏 → metrics 年化/夏普按 252/len 指数放大）；
    # 再平衡目标用执行日市值（旧实现 total_asset({}) 按 avg_cost 估值 → 浮盈被当
    # 现金、组合不复合）。
    # P（2026-08-09 低频再平衡）：rebalance_every = backtest.rebalance_every
    # （缺省取 ml.label_h——训练标签周期=调仓周期，20 日标签 + 每日调仓 = 信号
    # 频率错配（R4 实证：20 日模型+每日再平衡 -19.54%，换手反而升））。
    # 风控卖出不受频率限制（每日独立扫描，见主循环）。
    # P（2026-08-09 参照 qlib TopkDropoutStrategy）：max_drop = 每期最多替换
    # 持仓数（换手上限——D5 实证费用 11.15%/年，成本是最大敌人；0=不限制）。
    _max_drop = int(_bt.get("max_drop", 0) or 0)
    _rebal = int(_bt.get("rebalance_every", 0) or 0)
    if _rebal <= 0:
        _lh = (cfg.get("ml") or {}).get("label_h") or (_bt.get("ml") or {}).get("label_h")
        _rebal = int(_lh) if _lh else 1  # 仅显式配置 label_h 才低频；缺省每日
    _sig_days = [d for d in trade_dates[:-1] if d in signals]
    _sig_pos = {d: k for k, d in enumerate(_sig_days)}
    signal_of_exec = {i + 1: d for i, d in enumerate(trade_dates[:-1])
                      if d in signals and _sig_pos[d] % _rebal == 0}
    for i, date in enumerate(trade_dates):
        T = signal_of_exec.get(i)  # 当日要执行的信号日（None=纯估值日）
        # P（2026-08-15 时序修复）：上一交易日收盘触发的风控卖出在今日开盘成交。
        # 旧实现把 pending_sells 放在同一日收盘后立即用当日 open 成交（前视），
        # 且旧实现会让当日买入在收盘风控扫描前变为可卖（T+0）。
        for _sym, _reason in list(pending_sells.items()):
              _bk = _bar(_sym, date)
              if _bk.suspended or np.isnan(_bk.open):
                  continue
              _pos = broker.positions.get(_sym)
              if _pos and _pos.available_qty > 0:
                  _t = broker.sell(date, _sym, _pos.available_qty, _bk)
                  if _t:
                      _t = _t.__dict__
                      _t["reason"] = _reason
                      all_trades.append(_t)
              pending_sells.pop(_sym, None)
        if T is not None:
            # P（2026-08-10 动态仓位）：signals 值为 {"recs", "position_frac"}
            # 时按 regime 仓位系数缩放 target 权重（现金保留——回测与实盘一致）；
            # 兼容旧格式 list[(symbol, score)]
            _sig = signals[T]
            _pos_frac = None
            if isinstance(_sig, dict):
                _recs, _pos_frac = _sig["recs"], float(_sig.get("position_frac", 0.05))
            else:
                _recs = _sig
            if target_provider is not None:
                target = target_provider(T, broker)
            else:
                _wp = float(_bt.get("weight_power", 2.0))
                target = _top_k_weights(_recs, top_k, min_score, weight_power=_wp)
                # P（审查 P2 修复）：敞口语义对齐实盘——每只 position_frac×资本、
                # 最多 max_positions 只 → 目标权重和 = pf×N/100（旧实现 20×pf，
                # 中性 5%→100% 满仓——牛/中性无差别且超实盘 2.5 倍敞口）
                if _pos_frac is not None and _pos_frac > 0:
                    _np = _max_positions or 8  # 实盘 regime 中性档 8 只
                    # P（2026-08-11 修复）：pf 是小数（0.05=5%），实盘敞口=
                    # pf×N（8×5%=40%）——旧公式多除 100（0.4%——买不起一手）
                    _scale = min(1.0, _pos_frac * _np)
                    target = {s: w * _scale for s, w in target.items()}
                elif _pos_frac is not None:
                    target = {}  # 显式 0 = 空仓（与实盘 PaperStage 空仓门一致）
            # P（2026-08-09 同构）：持仓数上限（实盘 enforce_portfolio_caps 语义）——
            # 持仓已满时新候选不买；未满时按信号分保留剩余名额
            if _max_positions > 0:
                _n_hold = len(broker.positions)
                _new = [s for s in target if s not in broker.positions]
                if _n_hold >= _max_positions and _new:
                    target = {s: w for s, w in target.items()
                              if s in broker.positions}
                elif _new and len(_new) > (_max_positions - _n_hold):
                    _room = _max_positions - _n_hold
                    _sc = dict(_recs)
                    _keep = set(sorted(_new, key=lambda s: _sc.get(s, 0.0),
                                       reverse=True)[:_room])
                    target = {s: w for s, w in target.items()
                              if s in broker.positions or s in _keep}
            # P（2026-08-09 qlib TopkDropout）：换手上限——只保留信号分最高的
            # max_drop 只新候选（其余保持持仓现状）；配合下方"只卖最低分"实现
            # 每期最多替换 max_drop 只（qlib method_buy=top / method_sell=bottom）。
            if _max_drop > 0:
                _sc = dict(_recs)
                _news = [s for s in target if s not in broker.positions]
                if _news:
                    _news.sort(key=lambda s: _sc.get(s, 0.0), reverse=True)
                    _keep_new = set(_news[:_max_drop])
                    target = {s: w for s, w in target.items()
                              if s in broker.positions or s in _keep_new}
            exec_date = date
            closes = _closes_by_date(broker.positions, bars_lookup, exec_date)
            total = broker.total_asset(closes)
            threshold_v = rebalance_threshold * total
            _sell_candidates = [s for s in broker.positions.keys()
                                if s not in target]
            if _max_drop > 0 and _sell_candidates:
                # qlib method_sell=bottom：只卖信号分最低的 max_drop 只
                _sc = dict(_recs)
                _sell_candidates.sort(key=lambda s: _sc.get(s, 0.0))
                _sell_candidates = _sell_candidates[:_max_drop]
            # P（2026-08-10 参照 qlib TopkDropout comb）：不卖高买低——有
            # 新买候选时，只允许卖出分数低于新买最低分的持仓（防无意义换手损耗）
            _new_buys = [s for s in target if s not in broker.positions]
            if _new_buys:
                _sc = dict(_recs)
                _min_new = min(_sc.get(s, 0.0) for s in _new_buys)
                _sell_candidates = [s for s in _sell_candidates
                                    if _sc.get(s, 0.0) < _min_new]
            for sym in _sell_candidates:
                bar = _bar(sym, exec_date)
                if bar.suspended or np.isnan(bar.open):
                    continue
                # P（2026-08-09 参照 qlib exchange）：一字跌停卖不出（open=跌停价）
                if bar.limit_down is not None and bar.open <= bar.limit_down * 1.001:
                    continue
                pos = broker.positions.get(sym)
                if pos and pos.available_qty > 0:
                    t = broker.sell(exec_date, sym, pos.available_qty, bar)
                    if t:
                        all_trades.append(t.__dict__)
            for sym, w in target.items():
                bar = _bar(sym, exec_date)
                if bar.suspended or np.isnan(bar.open):
                    continue
                price = bar.open
                if not price or price <= 0:
                    continue
                # P（2026-08-09 参照 qlib exchange）：一字涨停买不进（open=涨停价）
                if bar.limit_up is not None and price >= bar.limit_up * 0.999:
                    continue
                cur = broker.positions.get(sym)
                cur_val = cur.qty * price if cur else 0.0
                diff_val = total * min(w, max_position) - cur_val
                if abs(diff_val) < threshold_v:
                    continue
                if diff_val > 0:
                    t = broker.buy(exec_date, sym, diff_val / price, bar)
                    if t:
                        buy_dates[sym] = exec_date
                        days_held[sym] = 0
                else:
                    qty = min(int(-diff_val / price), cur.available_qty if cur else 0)
                    t = broker.sell(exec_date, sym, qty, bar)
                if t:
                    all_trades.append(t.__dict__)
                # T+1 结算统一移到每日收盘估值与风控扫描之后
        for _sym in list(broker.positions.keys()):
            days_held[_sym] = days_held.get(_sym, 0) + 1
        for _sym in list(peaks.keys()):
            if _sym not in broker.positions:
                peaks.pop(_sym, None)
                buy_dates.pop(_sym, None)
                days_held.pop(_sym, None)
        # 每日收盘估值（含非执行日——空仓也标记，0 信号路径可对照）
        closes = _closes_by_date(broker.positions, bars_lookup, date)
        equity_curve.append(broker.total_asset(closes))
        dates_out.append(date)
        # ---- P（2026-08-09 风控钩子）：每日独立风控扫描（低频再平衡 + 每日止损）----
        if rr_enabled and broker.positions:
            _close_map = _closes_by_date(broker.positions, bars_lookup, date)
            for _sym in list(broker.positions.keys()):
                _pos = broker.positions.get(_sym)
                if _pos is None or _pos.qty <= 0:
                    continue
                _bk = _bar(_sym, date)
                if _bk.suspended or np.isnan(_bk.open):
                    continue
                _close = _close_map.get(_sym)
                if not _close or np.isnan(_close):
                    continue
                peaks[_sym] = max(peaks.get(_sym, 0.0), float(_close))
                _d = days_held.get(_sym, 0)
                _ma20 = _ma_asof(_close_seqs.get(_sym), date, _ma_period)
                _ma20p = _ma_asof(_close_seqs.get(_sym), date, _ma_period, offset=1)
                _bought_today = buy_dates.get(_sym) == date
                _ns = None
                if news_by_date is not None:
                    _ns = (news_by_date.get(date) or {}).get(_sym)
                _rsi, _bias, _m5, _m20 = _tech_asof(_close_seqs.get(_sym), date)
                from aiq.portfolio.rules import exit_reasons
                _reasons = exit_reasons(
                    close=float(_close),
                    avg_cost=float(_pos.avg_cost) if _pos.avg_cost else None,
                    peak=peaks.get(_sym, 0.0) or None,
                    days_held=_d, bought_today=_bought_today,
                    ma20=_ma20, ma20_prev=_ma20p,
                    news_score=_ns, rules=rr,
                    rsi14=_rsi, bias_ma20=_bias, mom5=_m5, mom20=_m20)
                if _reasons:
                    pending_next_sells[_sym] = ";".join(_reasons)
        # ---- P（2026-08-09 风控钩子）：每日独立风控扫描（低频再平衡 + 每日止损）----
        _legacy_risk_block = """
            # P（审查 P1-2/P1-3 修复）：①MA 用 as-of 收盘序列（整窗=look-ahead）；
            # ②风控触发→记录待卖（次日开盘成交——收盘触发次日卖，与实盘一致）
            _close_map = _closes_by_date(broker.positions, bars_lookup, date)
            for _sym in list(broker.positions.keys()):
                _pos = broker.positions.get(_sym)
                if _pos is None or _pos.qty <= 0:
                        continue
                _bk = _bar(_sym, date)
                if _bk.suspended or np.isnan(_bk.open):
                        continue
                    _close = _close_map.get(_sym)
                    if not _close or np.isnan(_close):
                        continue
                    peaks[_sym] = max(peaks.get(_sym, 0.0), float(_close))
                    _d = days_held.get(_sym, 0)
                    # P（2026-08-12 Portfolio 层重写）：退出规则单一实现 =
                    # aiq.portfolio.rules.exit_reasons（此前与实盘
                    # apply_risk_rules 语义分叉：固定止盈线/无盈利门槛/无买入冷却）
                    _ma20 = _ma_asof(_close_seqs.get(_sym), date, _ma_period)
                    _ma20p = _ma_asof(_close_seqs.get(_sym), date, _ma_period, offset=1)
                    _bought_today = buy_dates.get(_sym) == date
                    _ns = None
                    if news_by_date is not None:
                        _ns = (news_by_date.get(date) or {}).get(_sym)
                    # P（2026-08-15 高位抛售）：as-of 技术指标传入（默认关，开关见 rules）
                    _rsi, _bias, _m5, _m20 = _tech_asof(_close_seqs.get(_sym), date)
                    from aiq.portfolio.rules import exit_reasons
                    _reasons = exit_reasons(
                        close=float(_close),
                        avg_cost=float(_pos.avg_cost) if _pos.avg_cost else None,
                        peak=peaks.get(_sym, 0.0) or None,
                        days_held=_d, bought_today=_bought_today,
                        ma20=_ma20, ma20_prev=_ma20p,
                        news_score=_ns, rules=rr,
                        rsi14=_rsi, bias_ma20=_bias, mom5=_m5, mom20=_m20)
                    if _reasons:
  """
        # 待卖清单：次日开盘成交（收盘触发→次日撮合）
        for _sym, _reason in list(pending_sells.items()):
            _bk = _bar(_sym, date)
            if _bk.suspended or np.isnan(_bk.open):
                continue
            _pos = broker.positions.get(_sym)
            if _pos and _pos.available_qty > 0:
                _t = broker.sell(date, _sym, _pos.available_qty, _bk)
                if _t:
                    _t = _t.__dict__
                    _t["reason"] = _reason
                    all_trades.append(_t)
            pending_sells.pop(_sym, None)
        pending_sells = pending_next_sells
        pending_next_sells = {}
        broker.next_day()

        pos_snapshots.append({s: p.qty for s, p in broker.positions.items()})

    bench_curve = None
    if benchmark is not None and not benchmark.empty:
        bm = benchmark.copy()
        bm["trade_date"] = bm["trade_date"].astype(str)
        # P：0 信号路径（空仓）也用整窗基准曲线——空仓躲跌/踏空是有价值对照
        bm = bm[bm["trade_date"].isin(dates_out if dates_out else trade_dates)]\
            .sort_values("trade_date")
        if len(bm) >= 2:
            bench_curve = bm["close"].astype(float).tolist()
            if dates_out:
                bench_curve = bench_curve[:len(equity_curve)]

    metrics = compute_metrics(np.array(equity_curve), all_trades,
                              np.array(bench_curve) if bench_curve else None)
    return BacktestResult(run_id=run_id, equity_curve=equity_curve, dates=dates_out,
                          trades=all_trades, positions_by_date=pos_snapshots,
                          metrics=metrics, benchmark_curve=bench_curve)
