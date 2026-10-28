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
    # P（审计 D P1-5）：曲线开头被剔除的 warmup 平盘点数（首个成交日之前）
    warmup_days: int = 0


def _detect_warmup(dates: list[str], equity: list[float],
                   trades: list[dict]) -> int:
    """warmup 点数 = 首个成交日之前的曲线点数（保留 1 个锚点）。

    保留锚点是为了让**首笔成交当日的收益**（开盘买入 → 收盘）落在有效窗口内；
    不保留则等于丢掉第一个交易日。无成交时退化为"首个净值变动点之前"的点数；
    全程平盘（从未交易）返回 0，交由 metrics 的 min_annualize_days 兜底。
    """
    n = len(equity)
    if not dates or n < 2:
        return 0
    i0 = None
    if trades:
        ts = str(trades[0].get("ts") or "")[:10]
        if ts in dates:
            i0 = dates.index(ts)
    if i0 is None:
        _d = np.abs(np.diff(np.asarray(equity, dtype=float)))
        _nz = np.nonzero(_d > 1e-9)[0]
        i0 = int(_nz[0]) + 1 if len(_nz) else 0
    return max(0, min(i0 - 1, n - 2))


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
    # 2026-10-28（口径缺口 ② 配套）：list 信号的单只上限也应对齐实盘 max_frac
    # （生产 0.08），否则默认 param max_position=0.3 → 单只最多 30%，与实盘脱节。
    max_position = float(_bt.get("list_max_position", max_position))
    # =====================================================================
    # D16（t3 审计 §0-15 / §5.6，2026-10-27）：**backtest.fill_on 配置从未被消费**。
    # config_schema.BacktestConfig 早已声明 fill_on ∈ {next_open, same_close}，但引擎
    # 恒按 "T 收盘信号 → T+1 开盘成交" 撮合（执行日映射 i+1、成交价取 open），
    # 该键是死配置——用户设置 same_close 后回测结果**完全不变**，实验被静默抹平。
    # 现接线：
    #   next_open（默认）→ 保持旧行为逐字节不变；T 收盘信号，T+1 开盘成交。
    #   same_close       → 信号当日**收盘价**成交（研究/敏感度口径：假设能在收盘
    #                      那一刻按收盘价成交；实盘需盘中预判，仅用于一致性对照）。
    # 未知值告警并回退 next_open（口径不得静默改变）。
    # =====================================================================
    _bt_d = _bt if isinstance(_bt, dict) else {}
    _fill_on = str(_bt_d.get("fill_on", "next_open") or "next_open").strip().lower()
    if _fill_on not in ("next_open", "same_close"):
        logger.warning("未知 backtest.fill_on=%r（回退 next_open）", _fill_on)
        _fill_on = "next_open"
    logger.info("回测成交时序：fill_on=%s（%s）", _fill_on,
                "T 收盘信号 → T+1 开盘成交"
                if _fill_on == "next_open" else "信号当日收盘成交（研究口径）")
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

    def _fill_bar(symbol: str, date: str) -> BarInfo:
        """D16：信号腿的成交 bar——next_open 取开盘价，same_close 取收盘价。

        为什么单独抽一个而不改 _bar()：_bar() 还服务两处**必须**按 T+1 开盘处理的
        路径——①上一交易日收盘触发的风控卖出（pending_sells，T+1 开盘成交）；
        ②收盘风控扫描的停牌判定。若把 _bar() 直接切到收盘价，风控卖出时序会被
        一起改掉（引入当日成交前视）。因此只把**信号驱动的买卖腿**换成 _fill_bar。

        已知近似：same_close 下涨跌停判定沿用"成交价（收盘价）是否贴板"——收盘价
        贴涨停视为买不进（保守），贴跌停视为卖不出。日线无法还原盘中能否成交。
        """
        b = bar_frames.get(symbol, {}).get(date)
        if not b:
            return BarInfo(open=np.nan, suspended=True)
        _px = b.get("close") if _fill_on == "same_close" else b.get("open")
        if _px is None or pd.isna(_px):
            # 缺字段兜底：同日另一价格字段（旧数据只有 close/open 之一时仍可撮合）
            _px = b.get("open") if _fill_on == "same_close" else b.get("close")
        return BarInfo(open=float(_px),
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
    # D19（t3 审计 §0-15 / §4.4）：**最后已知收盘价**。每日收盘把当日有效 close
    # 并入；停牌/缺 bar 的持仓按它估值，而不是退回 avg_cost（旧行为把停牌期浮亏
    # 冻结在成本价，净值曲线失真，且"开盘决策的仓位基数"跟着失真）。
    last_close: dict[str, float] = {}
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
    # P（审计 D P1-10 双键漂移）：实盘读 signals.rebalance_every_days /
    # signals.max_drop，回测原来只读 backtest.rebalance_every / backtest.max_drop
    # ——而 config.yaml 里**根本没有 backtest.\***，回测完全忽略实盘配置（只靠
    # label_h=20 巧合对齐）。现统一：signals.* 优先，缺失回退 backtest.*，
    # 并打印实际生效来源。改 signals.rebalance_every_days 时回测结果必须随之变化。
    _sig_cfg = cfg.get("signals") if isinstance(cfg.get("signals"), dict) else {}
    _bt_cfg = _bt if isinstance(_bt, dict) else {}

    def _resolve(sig_key: str, bt_key: str, default=0) -> tuple[object, str]:
        if _sig_cfg.get(sig_key) is not None:
            return _sig_cfg.get(sig_key), f"signals.{sig_key}"
        if _bt_cfg.get(bt_key) is not None:
            return _bt_cfg.get(bt_key), f"backtest.{bt_key}"
        return default, "default"

    _max_drop, _max_drop_src = _resolve("max_drop", "max_drop", 0)
    _max_drop = int(_max_drop or 0)
    _rebal, _rebal_src = _resolve("rebalance_every_days", "rebalance_every", 0)
    _rebal = int(_rebal or 0)
    if _rebal <= 0:
        _lh = (cfg.get("ml") or {}).get("label_h") or (_bt.get("ml") or {}).get("label_h")
        _rebal = int(_lh) if _lh else 1  # 仅显式配置 label_h 才低频；缺省每日
        _rebal_src = f"{_rebal_src} → ml.label_h"
    logger.info("回测换仓参数：rebalance_every=%d（来源 %s）、max_drop=%d（来源 %s）",
                _rebal, _rebal_src, _max_drop, _max_drop_src)
    _sig_days = [d for d in trade_dates[:-1] if d in signals]
    _sig_pos = {d: k for k, d in enumerate(_sig_days)}
    # D16：执行日映射随成交时序切换——
    #   next_open：信号日 d 在**下一交易日**（i+1）开盘成交（旧行为）；
    #   same_close：就在信号日 d **当日**（i）收盘成交。
    # 两种口径用**同一批信号日**（trade_dates[:-1] + 每 _rebal 个），保证只有
    # "成交价/成交日"一个变量不同，A/B 可归因。末日信号两种口径都不成交：
    # next_open 没有下一交易日；same_close 刻意保留同一节拍（换仓日期集合一致）。
    if _fill_on == "same_close":
        signal_of_exec = {i: d for i, d in enumerate(trade_dates[:-1])
                          if d in signals and _sig_pos[d] % _rebal == 0}
    else:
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
            # P（2026-08-16 parity 根治）：dict 信号（replay 全链路）的敞口语义
            # 与实盘 AggregateStage 完全同构——
            #   每只 target = position_frac（扁平，非评分加权归一），
            #   单只上限 max_frac，总敞口 = 候选数×pf（候选稀疏日不满仓——
            #   旧实现按 pf×N 投满，稀疏日虚增敞口）；max_positions 用当日
            #   regime 档（牛 10/熊 6），不再恒用基础 8。
            # list 信号（离线 ML-only 快速回测）保留评分加权旧口径。
            _sig = signals[T]
            _pos_frac = None
            _max_frac_sig = None
            _max_pos_sig = None
            _sell_recs: list[str] = []
            if isinstance(_sig, dict):
                _recs = _sig["recs"]
                _pos_frac = float(_sig.get("position_frac", 0.05))
                _max_frac_sig = _sig.get("max_frac")
                _max_pos_sig = _sig.get("max_positions")
                # P（审计 D-5 回放卖出语义修复）：卖出信号与买入候选**分流**。
                # 旧实现把 sell 混进 recs 且丢弃 action → 引擎把卖出标的当买入
                # 候选处理，卖出建议被彻底忽略（回放卖出腿丢失）。
                _sell_recs = [str(s).zfill(6) for s in (_sig.get("sells") or [])]
                _buys_only: list[tuple[str, float]] = []
                for _it in _recs:
                    if len(_it) >= 3 and str(_it[2]) == "sell":
                        _sell_recs.append(str(_it[0]).zfill(6))
                    else:
                        _buys_only.append((str(_it[0]).zfill(6), float(_it[1])))
                _recs = _buys_only
            else:
                _recs = _sig
            if target_provider is not None:
                target = target_provider(T, broker)
            elif _pos_frac is not None:
                if _pos_frac <= 0:
                    target = {}  # 显式 0 = 空仓（与实盘 PaperStage 空仓门一致）
                else:
                    _picked = list(_top_k_weights(_recs, top_k, min_score).keys())
                    _cap = float(_max_frac_sig) if _max_frac_sig else _pos_frac
                    target = {s: min(_pos_frac, _cap) for s in _picked}
            else:
                _wp = float(_bt.get("weight_power", 2.0))
                target = _top_k_weights(_recs, top_k, min_score, weight_power=_wp)
                # 2026-10-28（口径缺口 ②）：list 信号旧口径=top-k 评分加权**满仓**
                # （k=10 → 合计 ~100%），而生产是每只 position_frac（5%）→ 总敞口 ~50%。
                # backtest.apply_live_sizing=true 时由 backtest.py 算出敞口系数放进
                # list_signal_exposure，这里按系数缩放目标权重，剩余留现金（更接近实盘）。
                _expo = _bt.get("list_signal_exposure")
                if _expo is not None:
                    _expo = max(0.0, min(1.0, float(_expo)))
                    if _expo < 1.0:
                        target = {s: w * _expo for s, w in target.items()}
            # ---- 目标持仓集 / 名额 / 卖出集（审计 D P1-3 满仓换仓修复）----
            # 旧实现先按"满仓"把 target 裁成"仅持仓交集"——候选全部为新标的时
            # target 直接被裁成空集，随后"持仓 ∉ target"推出卖出集 = 全部持仓，
            # 而买入腿已无候选 → **当日清仓且一笔不买（净持仓归零）**，下个周期
            # 再全量重建，费用/换手被大幅虚增。现改为：先算新候选排名与名额，
            # 用"卖出释放的名额"成对补回新候选（与实盘 free_slots 同构），
            # 未让位的持仓本期不动。
            # held_scores: {持仓 symbol: 当日分数}（回放传入原始/最终分，用于
            # "不卖高买低"比较——候选分未覆盖持仓时旧实现按 0 处理=恒让位）。
            _score_of: dict[str, float] = {}
            if isinstance(_sig, dict) and isinstance(_sig.get("held_scores"), dict):
                _score_of = {str(k).zfill(6): float(v)
                             for k, v in _sig["held_scores"].items()}
            _score_of.update(dict(_recs))
            # 持仓数上限：dict 路径用当日 regime 档（与实盘同源），list 路径用基础档
            _np_eff = int(_max_pos_sig) if _max_pos_sig else _max_positions
            _held = list(broker.positions.keys())
            _new = [s for s in target if s not in broker.positions
                    and s not in _sell_recs]
            _new.sort(key=lambda s: _score_of.get(s, 0.0), reverse=True)
            # 换手上限：每期最多新开 max_drop 只（qlib method_buy=top）
            # 2026-10-27（审计 P0）：实盘 signals.max_drop 只约束"替换卖出"
            # （risk_rules.holdings_rebalance_sell），买入名额由 slots 决定；
            # 引擎此前把它也用在**新开仓**上 → 每个调仓日（默认 20 交易日）
            # 最多开 2 只新仓，空仓→5 只需约 60 个交易日，期间现金闲置。
            # 现在由 backtest.cap_new_opens 控制（默认 True 保留历史口径；
            # 做仓位/集中度 A/B 与 live-parity 时必须设 False）。
            if _max_drop > 0 and bool(_bt.get("cap_new_opens", True)):
                _new = _new[:_max_drop]
            _sell_set: set[str] = {s for s in _sell_recs if s in broker.positions}
            _hold_as_is: set[str] = set()
            # 只有"信号驱动"的目标集才允许"未让位的持仓本期不动"；target_provider
            # （RL 等）给出的是**完整目标权重**，未在目标里的持仓该卖就卖。
            _sig_driven = target_provider is None
            if _np_eff > 0:
                _room = max(0, _np_eff - len(_held))
                if len(_new) > _room:
                    # 名额不足 → 卖出释放名额（成对换仓）。只淘汰分数**低于新买
                    # 最低分**的持仓（不卖高买低）；分数未知的持仓保守保留。
                    _need = len(_new) - _room
                    _min_new = min((_score_of.get(s, 0.0) for s in _new), default=None)
                    _evictable = [s for s in _held
                                  if s in _score_of and s not in target
                                  and s not in _sell_set]
                    if _min_new is not None:
                        _evictable = [s for s in _evictable
                                      if _score_of.get(s, 0.0) < _min_new]
                    _evictable.sort(key=lambda s: _score_of.get(s, 0.0))
                    _evict = _evictable[:_need]
                    _sell_set.update(_evict)
                    _room += len(_evict)
                    # 未被淘汰的持仓本期不动——否则"清仓且一笔不买"照样发生
                    if _sig_driven:
                        _hold_as_is = set(_held) - _sell_set
                _new = _new[:_room]
            target = {s: w for s, w in target.items()
                      if s in _new or (s in broker.positions and s not in _sell_set)}
            _sell_candidates = [s for s in broker.positions
                                if s not in target and s not in _hold_as_is]
            # P（2026-08-10 参照 qlib TopkDropout comb）：不卖高买低——有
            # 新买候选时，只允许卖出分数低于新买最低分的持仓（防无意义换手损耗）。
            # 让位卖出（_sell_set）与显式卖出信号不受此限。
            if _new:
                _min_new = min(_score_of.get(s, 0.0) for s in _new)
                _sell_candidates = [s for s in _sell_candidates
                                    if s in _sell_set or s in _sell_recs
                                    or _score_of.get(s, 0.0) < _min_new]
            if _max_drop > 0 and _sell_candidates:
                # qlib method_sell=bottom：只卖信号分最低的 max_drop 只
                _sell_candidates.sort(key=lambda s: _score_of.get(s, 0.0))
                _sell_candidates = _sell_candidates[:_max_drop]
            exec_date = date
            # P（审计 D P1-4 前视修复）：开盘决策的仓位基数改用**决策时刻可知**
            # 的口径——T-1 收盘总资产（cash 已含今日开盘卖出回款；持仓按 T-1
            # 收盘价估值）。旧实现用 exec_date 当日**收盘**总资产定仓位，收盘价
            # 在开盘不可知 → 权重含未来信息（当日大涨/大跌的持仓系统性偏差），
            # 且"当日先卖后买"的现金约束被高估。
            _basis_date = trade_dates[i - 1] if i > 0 else None
            if _basis_date is not None:
                # D19：仓位基数同样用**最后已知收盘价**估值（last_close 截至 T-1）。
                # 旧实现只取 T-1 当日 close，停牌/缺 bar 的持仓退回 avg_cost →
                # 开盘决策的仓位基数被低估/高估（停牌股浮亏被抹平）。
                total = broker.total_asset(last_close)
            else:
                total = broker.cash  # 首个交易日无 T-1 → 以现金为基期（空仓）
            threshold_v = rebalance_threshold * total
            for sym in _sell_candidates:
                # D16：信号驱动卖出用成交 bar（same_close 下为当日收盘价）
                bar = _fill_bar(sym, exec_date)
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
            # 卖出腿成交后再核名额：停牌/一字跌停/换手上限都可能让卖出少成交，
            # "没腾出来的名额"不得被买入腿占用（否则突破 max_positions）。
            _free_new = (max(0, _np_eff - len(broker.positions))
                         if _np_eff > 0 else None)
            _opened = 0
            for sym, w in target.items():
                if sym in _hold_as_is:
                    continue
                # D16：信号驱动买入用成交 bar（same_close 下为当日收盘价）
                bar = _fill_bar(sym, exec_date)
                if bar.suspended or np.isnan(bar.open):
                    continue
                price = bar.open
                if not price or price <= 0:
                    continue
                # P（2026-08-09 参照 qlib exchange）：一字涨停买不进（open=涨停价）
                if bar.limit_up is not None and price >= bar.limit_up * 0.999:
                    continue
                cur = broker.positions.get(sym)
                if cur is None and _free_new is not None and _opened >= _free_new:
                    continue
                cur_val = cur.qty * price if cur else 0.0
                _tgt_val = total * min(w, max_position)
                diff_val = _tgt_val - cur_val
                # P（审计 D P0-3 熊市死区修复）：**建仓/加仓方向**的再平衡阈值
                # 改为相对量 min(绝对阈值, 目标金额×0.5)——旧实现 abs(diff) <
                # 0.05×total 直接 continue，而 bear position_frac=0.03（低宽度
                # 减半 0.015）恒小于阈值 → **熊市一笔不建**（真实引擎复现 0 笔
                # 成交，scan 的 bear_pfs 网格实际空转）。减仓方向仍用绝对阈值
                # （价值型减仓不因目标金额小而变成高频噪声交易）。
                if diff_val > 0:
                    if diff_val < min(threshold_v, 0.5 * max(_tgt_val, 0.0)):
                        continue
                elif abs(diff_val) < threshold_v:
                    continue
                if diff_val > 0:
                    t = broker.buy(exec_date, sym, diff_val / price, bar)
                    if t:
                        if cur is None:
                            _opened += 1
                        buy_dates[sym] = exec_date
                        days_held[sym] = 0
                else:
                    qty = min(int(-diff_val / price), cur.available_qty if cur else 0)
                    t = broker.sell(exec_date, sym, qty, bar)
                if t:
                    all_trades.append(t.__dict__)
                # T+1 结算统一移到每日收盘估值与风控扫描之后
        # D20（t3 审计 §0-12 / §4.3）：**买入当日 days_held 必须为 0**。
        # 实盘 risk_rules.compute_hold_days = count_trade_days-1（买入当日 0、
        # 第 20 个交易日 20）；旧引擎在买入当日先写 0、收盘前又无条件 +1 →
        # 买入当日=1，时间止损（time_stop_days=20）**比实盘早 1 个交易日**触发，
        # "20 日持有期"口径整体偏移。现：当日买入的重置为 0（不再 +1），其余 +1。
        for _sym in list(broker.positions.keys()):
            if buy_dates.get(_sym) == date:
                days_held[_sym] = 0
            else:
                days_held[_sym] = days_held.get(_sym, 0) + 1
        for _sym in list(peaks.keys()):
            if _sym not in broker.positions:
                peaks.pop(_sym, None)
                buy_dates.pop(_sym, None)
                days_held.pop(_sym, None)
        # 每日收盘估值（含非执行日——空仓也标记，0 信号路径可对照）
        closes = _closes_by_date(broker.positions, bars_lookup, date)
        # D19：把当日有效收盘并入"最后已知收盘价"，停牌/缺 bar 的持仓按最近一次
        # 有效收盘估值（旧实现退回 avg_cost → 长期停牌期间净值冻结在成本）。
        last_close.update(closes)
        equity_curve.append(broker.total_asset(last_close))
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
        # 待卖清单滚动交接：T 收盘触发 → T+1 日首开盘撮合。
        #
        # P2-17（2026-10-25 审查）：**必须合并而不是替换**。旧实现
        # `pending_sells = pending_next_sells` 会把今日因停牌/无开盘价而
        # `continue` 跳过的待卖单**永久丢弃**——与上一行注释"停牌残留票自然顺延"
        # 直接矛盾。后果：回测对停牌股的风控退出系统性偏乐观（该卖没卖，
        # 复牌后继续享受上涨），而实盘该单会一直挂着。
        #
        # 已知边界：若个股长期停牌/退市，待卖单会一直顺延（这是刻意选择——
        # 与实盘一致：持仓未卖出就该一直挂着）。回测的持仓估值用停牌前最后价，
        # 不会因此虚增净值。
        pending_sells = {**pending_sells, **pending_next_sells}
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

    # ---- 指标口径（审计 D P1-5）：剔除 warmup 平盘段 ----
    # 曲线仍保留完整序列（前端画图连续），但年化/波动/夏普/回撤只在**首个成交日
    # 起**的有效窗口上计算；`backtest.warmup_days` 可显式覆盖（0/缺省 = 自动）。
    _warmup = 0
    if isinstance(_bt, dict):
        _warmup = int(_bt.get("warmup_days", 0) or 0)
    if _warmup <= 0:
        _warmup = _detect_warmup(dates_out, equity_curve, all_trades)
    _min_ann = 60
    if isinstance(_bt, dict):
        _min_ann = int(_bt.get("min_annualize_days", 60) or 60)
    metrics = compute_metrics(np.array(equity_curve), all_trades,
                              np.array(bench_curve) if bench_curve else None,
                              warmup_days=_warmup, dates=dates_out,
                              min_annualize_days=_min_ann)
    return BacktestResult(run_id=run_id, equity_curve=equity_curve, dates=dates_out,
                          trades=all_trades, positions_by_date=pos_snapshots,
                          metrics=metrics, benchmark_curve=bench_curve,
                          warmup_days=_warmup)
