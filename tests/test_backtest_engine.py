"""回测引擎时序测试：末日信号不成交；成交日 = T 后首个交易日。

另含审计 D（2026-10-22）回归：熊市建仓死区、满仓换仓清仓、开盘决策前视。
"""

from __future__ import annotations

import pandas as pd
import pytest

from aiq.backtest.engine import run_backtest

CFG = {"initial_capital": 1_000_000.0, "commission_rate": 0.00025,
       "min_commission": 5.0, "stamp_tax_rate": 0.0005,
       "transfer_fee_rate": 0.00001, "slippage": 0.001}


def _bars(dates: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    for sym in ["600519", "600000", "000001"]:
        rows = []
        for i, d in enumerate(dates):
            price = 10.0 + i
            rows.append({"symbol": sym, "trade_date": d, "open": price,
                         "close": price + 0.1, "high": price + 0.2,
                         "low": price - 0.1, "limit_up": price * 1.1,
                         "limit_down": price * 0.9, "suspended": 0})
        out[sym] = pd.DataFrame(rows)
    return out


def test_last_day_signal_not_executed():
    """末日信号无 T+1 执行日：不产生成交，但净值仍标记到末日。"""
    dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    bars = _bars(dates)
    signals = {"2024-01-02": [("600519", 0.9)], "2024-01-05": [("600000", 0.8)]}
    res = run_backtest(CFG, signals, bars, top_k=1)
    exec_dates = [t["ts"] for t in res.trades]
    assert "2024-01-05" not in exec_dates       # 末日信号未成交
    assert res.dates[-1] == "2024-01-05"        # 净值覆盖到末日


def test_exec_date_is_next_trade_day():
    """成交发生在 T 后首个交易日（即使该日无信号），而非 T 当日。"""
    dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    bars = _bars(dates)
    signals = {"2024-01-02": [("600519", 0.9)]}
    res = run_backtest(CFG, signals, bars, top_k=1)
    assert len(res.trades) == 1
    assert res.trades[0]["ts"] == "2024-01-03"
    assert res.trades[0]["side"] == "buy"


def test_skip_day_between_signals():
    """决策日不连续时（停牌/无信号日），成交仍发生在 T 的下一个交易日。"""
    dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    bars = _bars(dates)
    # 决策日 01-02 与 01-04 之间隔了 01-03
    signals = {"2024-01-02": [("600519", 0.9)], "2024-01-04": [("600000", 0.8)]}
    res = run_backtest(CFG, signals, bars, top_k=1)
    exec_dates = [t["ts"] for t in res.trades]
    assert "2024-01-03" in exec_dates           # 01-02 信号在 01-03 成交
    assert "2024-01-05" in exec_dates           # 01-04 信号在 01-05 成交


# ---------------- 每日再平衡（P0-3） ----------------

def _run_with_provider(dates, provider, threshold=0.05):
    bars = _bars(dates)
    signals = {d: [] for d in dates}            # 决策日由 signals keys 驱动
    return run_backtest(CFG, signals, bars, top_k=1,
                        target_provider=lambda d, b=None: provider.get(d, {}),
                        rebalance_threshold=threshold)


def test_rebalance_reduces_position():
    """权重 0.4 → 0.2 触发减仓（已持仓可再平衡，不再只做一次建仓）。"""
    dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    provider = {"2024-01-02": {"600519": 0.4}, "2024-01-03": {"600519": 0.2}}
    res = _run_with_provider(dates, provider)
    sides = [t["side"] for t in res.trades]
    assert sides[0] == "buy"
    assert "sell" in sides                        # 减仓发生
    # 末次净值仍为正（持仓未清空）
    assert res.equity_curve[-1] > 0


def test_rebalance_adds_position():
    """权重 0.2 → 0.4 触发加仓（买入发生在已持仓之上）。"""
    dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    provider = {"2024-01-02": {"600519": 0.2}, "2024-01-03": {"600519": 0.4}}
    res = _run_with_provider(dates, provider)
    sides = [t["side"] for t in res.trades]
    assert sides.count("buy") >= 2                # 建仓 + 加仓


def test_no_trade_within_threshold():
    """权重差 0.01 < 默认阈值 0.05：不触发调仓。"""
    dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    provider = {"2024-01-02": {"600519": 0.4}, "2024-01-03": {"600519": 0.41}}
    res = _run_with_provider(dates, provider)
    assert len(res.trades) == 1                   # 仅建仓一笔



def test_risk_sell_executes_next_trade_day_not_same_day():
    """收盘触发风控卖出后，必须下一交易日开盘成交（防前视/当日买卖）。"""
    dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    bars = _bars(dates)
    signals = {"2024-01-02": [("600519", 0.9)]}
    res = run_backtest(CFG, signals, bars, top_k=1,
                       news_by_date={"2024-01-03": {"600519": -0.5}})
    trades = res.trades
    assert [t["side"] for t in trades] == ["buy", "sell"]
    assert trades[0]["ts"] == "2024-01-03"          # T+1 买入
    assert trades[1]["ts"] == "2024-01-04"          # 风控卖出在下一交易日


# ---------------- 审计 D 回归（2026-10-22）----------------

#: 零费率/零滑点：让"买多少股"完全由口径决定，便于数值断言
CFG0 = {"initial_capital": 1_000_000.0, "commission_rate": 0.0,
        "min_commission": 0.0, "stamp_tax_rate": 0.0,
        "transfer_fee_rate": 0.0, "slippage": 0.0}
CFG_NO_RISK = {"backtest": CFG0, "risk_rules": {"enabled": False}}


def _flat_bars(syms: list[str], dates: list[str], price: float = 10.0,
               overrides: dict | None = None) -> dict[str, pd.DataFrame]:
    """构造平价日线（无停牌/涨跌停约束）；overrides={sym: {date: dict}} 可覆盖。"""
    out = {}
    for sym in syms:
        rows = []
        for d in dates:
            row = {"symbol": sym, "trade_date": d, "open": price, "close": price,
                   "high": price, "low": price, "limit_up": price * 2.0,
                   "limit_down": price * 0.1, "suspended": 0}
            row.update(((overrides or {}).get(sym) or {}).get(d) or {})
            rows.append(row)
        out[sym] = pd.DataFrame(rows)
    return out


def test_bear_position_frac_builds_position():
    """P0-3 死区回归：bear position_frac=0.03 / 宽度减半 0.015 必须能建仓。

    旧引擎 `abs(diff) < rebalance_threshold(0.05)*total` → 0.03*total 恒小于
    阈值 → **熊市一笔不建**（真实引擎复现 0 笔成交，scan 的 bear_pfs 网格空转）。
    """
    dates = [f"2026-01-{d:02d}" for d in range(5, 15)]
    syms = ["600001", "600002"]
    bars = _flat_bars(syms, dates)
    for pf in (0.03, 0.015):
        sig = {dates[0]: {"recs": [(syms[0], 0.9), (syms[1], 0.8)],
                          "position_frac": pf, "max_positions": 6,
                          "max_frac": 0.15}}
        res = run_backtest(CFG_NO_RISK, sig, bars, top_k=5, trade_dates=dates)
        buys = [t for t in res.trades if t["side"] == "buy"]
        assert len(buys) == 2, f"bear pf={pf} 未建仓（成交 {len(res.trades)} 笔）"
        # 实际敞口 ≈ 2 × pf（未被阈值吞成 0，也没有被放大）
        mv = sum(q for q in res.positions_by_date[-1].values()) * 10.0
        assert mv == pytest.approx(2 * pf * 1_000_000.0, rel=0.02)


def test_full_book_rotation_keeps_target_positions():
    """P1-3 满仓换仓回归：满仓 + 候选全部为新标的时必须成对换仓。

    旧引擎把 target 裁成"仅持仓交集"（全为新候选 → 空集）→ 当日**全部清仓且
    一笔不买**（净持仓归零、下期再全量重建，费用/换手虚增）。
    """
    dates = [f"2026-02-{d:02d}" for d in range(1, 20)]
    syms = [f"6000{i:02d}" for i in range(1, 21)]
    bars = _flat_bars(syms, dates)
    d0, d1 = dates[0], dates[1]
    sig = {
        d0: {"recs": [(s, 0.90 - 0.01 * i) for i, s in enumerate(syms[:8])],
             "position_frac": 0.08, "max_positions": 8, "max_frac": 0.15},
        # 次期候选全部为新标的；持仓当日分数落在池外档（回放里被"已持仓不加仓"
        # 降级 → final_score=0.5）→ 新候选严格更优
        d1: {"recs": [(s, 0.95 - 0.01 * i) for i, s in enumerate(syms[8:16])],
             "position_frac": 0.08, "max_positions": 8, "max_frac": 0.15,
             "held_scores": {s: 0.50 for s in syms[:8]}},
    }
    res = run_backtest(CFG_NO_RISK, sig, bars, top_k=8, trade_dates=dates)

    # 建仓后每个交易日的持仓数恒为 8（旧实现在换仓日归零）
    n_pos = [len([q for q in snap.values() if q > 0])
             for snap in res.positions_by_date]
    assert n_pos[1] == 8
    assert n_pos[2] == 8, f"换仓日净持仓归零：{n_pos[:4]}"
    assert all(n > 0 for n in n_pos[1:]), f"出现空仓日：{n_pos}"
    # 卖出释放的名额被同批买入使用：换仓日买卖成对出现
    rotation = [t for t in res.trades if t["ts"] == dates[2]]
    assert {t["side"] for t in rotation} == {"buy", "sell"}
    assert len(rotation) == 16, f"换仓日应 8 卖 8 买，实际 {len(rotation)} 笔"


def test_open_decision_uses_prev_close_not_exec_day_close():
    """P1-4 前视回归：开盘决策的仓位基数用 T-1 收盘资产，不用 T 当日收盘。

    A 在 T 日收盘暴涨（10 → 40）；若用 T 收盘总资产定仓位，B 会被多买 24%
    （旧实现 1.24M → 99200 元；正确口径 1.00M → 80000 元）。
    """
    dates = ["2026-03-02", "2026-03-03", "2026-03-04", "2026-03-05", "2026-03-06"]
    a, b = "600001", "600002"
    over = {a: {dates[3]: {"close": 40.0, "high": 40.0, "limit_up": 55.0}}}
    bars = _flat_bars([a, b], dates, overrides=over)
    sig = {dates[0]: {"recs": [(a, 0.9)], "position_frac": 0.08,
                      "max_positions": 8, "max_frac": 0.15},
           dates[2]: {"recs": [(b, 0.9), (a, 0.8)], "position_frac": 0.08,
                      "max_positions": 8, "max_frac": 0.15}}
    res = run_backtest(CFG_NO_RISK, sig, bars, top_k=5, trade_dates=dates)

    buys_b = [t for t in res.trades if t["symbol"] == b and t["side"] == "buy"]
    assert len(buys_b) == 1
    # 目标 = 0.08 × T-1 收盘总资产(1,000,000) = 80,000 元 ÷ 开盘价 10 = 8000 股
    assert buys_b[0]["qty"] == 8000
    assert buys_b[0]["ts"] == dates[3]


def test_rebalance_params_read_signals_first_then_backtest():
    """P1-10 双键漂移：换仓参数 signals.* 优先，缺失回退 backtest.*（实盘同键）。"""
    dates = [f"2026-04-{d:02d}" for d in range(1, 12)]
    syms = ["600001", "600002", "600003", "600004", "600005"]
    bars = _flat_bars(syms, dates)
    # 每个决策日换一只新票 → 每个"执行日"必有买卖，可按成交日反推执行节拍
    sig = {dates[k]: {"recs": [(syms[k % 5], 0.9)], "position_frac": 0.5,
                      "max_positions": 8, "max_frac": 0.5}
           for k in range(len(dates) - 1)}

    cfg_sig = {"backtest": {**CFG0, "rebalance_every": 5},   # 旧键（应被 signals 覆盖）
               "risk_rules": {"enabled": False},
               "signals": {"rebalance_every_days": 2}}
    ts_sig = {t["ts"] for t in run_backtest(cfg_sig, sig, bars, top_k=1,
                                            trade_dates=dates).trades}
    assert ts_sig == {dates[1], dates[3], dates[5], dates[7], dates[9]}

    cfg_bt = {"backtest": {**CFG0, "rebalance_every": 3},   # 只剩旧键 → 回退
              "risk_rules": {"enabled": False}}
    ts_bt = {t["ts"] for t in run_backtest(cfg_bt, sig, bars, top_k=1,
                                           trade_dates=dates).trades}
    assert ts_bt == {dates[1], dates[4], dates[7], dates[10]}


# ---------------- 回放（replay）与实盘同源：卖出语义 + 组合层约束 ----------------

def _rec(sym: str, action: str, score: float) -> dict:
    return {"symbol": sym, "action": action, "final_score": score,
            "confidence": 0.9, "reasons": [], "is_candidate": action == "buy"}


def test_replay_signals_split_buy_and_sell(monkeypatch):
    """P1-11 / 卖出语义回归：回放必须保留 action，sell 不得混进买入候选。"""
    import aiq.pipeline.replay as rp
    import aiq.signals.decision as dec

    def fake_chain(cfg, ml, g, news, agents, holdings, board_map, ib, **kw):
        return ([_rec("600001", "buy", 0.90), _rec("600002", "sell", 0.60),
                 _rec("600003", "hold", 0.50)], "neutral")

    monkeypatch.setattr(dec, "build_decision_chain", fake_chain)
    features = pd.DataFrame({"date": ["2026-01-05"] * 3,
                             "symbol": ["600001", "600002", "600003"],
                             "score": [0.90, 0.60, 0.50]})
    cfg = {"signals": {"top_k_recommend": 5, "position_frac": 0.05,
                       "max_frac": 0.15},
           "risk_rules": {"max_positions": 8, "max_industry_frac": 0.0}}
    out = rp.build_replay_signals(
        cfg, object(), features, {}, {},
        holdings_by_date={"2026-01-05": {"600001", "600002"}},
        industry_map=None)
    sig = out["2026-01-05"]
    assert [s for s, _ in sig["recs"]] == ["600001"]      # 只有买入候选
    assert sig["sells"] == ["600002"]                     # 卖出单独承载
    assert sig["held_scores"] == {"600001": 0.90, "600002": 0.60}
    assert sig["position_frac"] == pytest.approx(0.05)


def test_replay_applies_portfolio_caps():
    """P1-11 回归：回放也过 enforce_portfolio_caps / enforce_topk_industry_cap。

    旧实现回放完全不调这两个函数 → "每行业 ≤2 只"与"持仓数上限"在回测里不存在
    （5 只全压一个行业也能成交），"回放与实盘同源"只对决策链前半段成立。
    """
    from aiq.pipeline.replay import _apply_portfolio_caps

    syms = ["600001", "600002", "600003", "600004", "600005"]
    ind = {"600001": "通信", "600002": "通信", "600003": "通信",
           "600004": "银行", "600005": "银行"}
    cfg = {"signals": {"top_k_recommend": 5, "max_per_industry_topk": 2},
           "risk_rules": {"max_positions": 8, "max_industry_frac": 0.0}}

    recs = [_rec(s, "buy", 0.90 - 0.01 * i) for i, s in enumerate(syms)]
    out = _apply_portfolio_caps(recs, {}, ind, cfg, "neutral", 5)
    buys = [r["symbol"] for r in out if r["action"] == "buy"]
    assert len([s for s in buys if ind[s] == "通信"]) == 2, buys
    assert "600003" not in buys            # 通信超配额 → 降级 hold（不补位）

    # 持仓数上限：满仓 8 只 + 0 卖出 → 新买一律降级
    held = {f"6000{i:02d}": {"qty": 1000, "last_price": 10.0} for i in range(6, 14)}
    recs2 = [_rec("600001", "buy", 0.9)]
    out2 = _apply_portfolio_caps(recs2, held, ind, cfg, "neutral", 5)
    assert out2[0]["action"] == "hold"
    assert any("持仓数已达上限" in r for r in out2[0]["reasons"])
