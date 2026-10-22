# -*- coding: utf-8 -*-
"""审计 D 修复前后指标对比（构造 300 天日线；不碰生产库、不跑全量回测）。

用法：
  python compare_metrics.py before   # 用基线 commit 8b76f4f 的 engine.py + 旧指标公式
  python compare_metrics.py after    # 用工作树当前 engine.py + 新指标公式

before 通过 `git show 8b76f4f:aiq/backtest/engine.py` 把旧引擎加载为独立模块运行
（不改工作树、不 stash——工作树里有其他 agent 的改动），并把旧 metrics 公式
（240 点年化 + CAGR 夏普 + 下标回撤日）注入旧引擎，保证"修复前"是真实可比数字。

两个场景（信号从第 201 个交易日起，前 200 天无信号 = warmup 平盘段）：
  A bear_pf  : position_frac=0.03（熊市档）——修复前 rebalance_threshold=0.05
               恒大于目标仓位 → 一笔不建；修复后应正常建仓。
  B full_new : 满仓 8 只 + 每期候选全新（8 只轮换）——修复前 target 被裁成空集
               → 当日清仓且一笔不买（净持仓归零）；修复后成对换仓、持仓数恒定 8。
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"E:\ai-quant")
sys.path.insert(0, str(ROOT))

OUT = ROOT / "research" / "_fix_bt_backtest"
N_DAYS = 300
WARMUP_END = 200          # 前 200 天无信号（warmup 平盘段）
SYMS = [f"6000{i:02d}" for i in range(1, 25)]
TOP_K = 8
BASELINE = "8b76f4f"


# --------------------------------------------------------------------------- #
# 旧指标公式（基线 metrics.py 原样复刻）
# --------------------------------------------------------------------------- #
def old_formula(equity, trades, benchmark=None, rf=0.02) -> dict:
    m: dict = {}
    equity = np.asarray(equity, dtype=float)
    if benchmark is not None and len(benchmark) >= 2:
        b = np.asarray(benchmark, dtype=float)
        m["benchmark_return"] = float(b[-1] / b[0] - 1)
    if len(equity) < 2:
        return m
    rets = np.diff(equity) / equity[:-1]
    m["total_return"] = float(equity[-1] / equity[0] - 1)
    n_years = (len(equity) - 1) / 252.0
    m["annual_return"] = (float((equity[-1] / equity[0]) ** (1 / n_years) - 1)
                          if n_years > 0 else 0.0)
    m["annual_vol"] = (float(np.std(rets, ddof=1) * math.sqrt(252))
                       if len(rets) > 1 else 0.0)
    vol = m["annual_vol"]
    m["sharpe"] = float((m["annual_return"] - rf) / vol) if vol > 1e-9 else 0.0
    peak = np.maximum.accumulate(equity)
    dd = equity / peak - 1.0
    m["max_drawdown"] = float(dd.min())
    m["max_drawdown_date"] = int(np.argmin(dd)) if len(dd) else None
    pnls = [t.get("pnl") for t in trades if t.get("pnl") is not None]
    wins = [p for p in pnls if p > 0]
    m["n_trades"] = len(trades)
    m["win_rate"] = float(len(wins) / len(pnls)) if pnls else 0.0
    m["avg_pnl"] = float(np.mean(pnls)) if pnls else 0.0
    gw = sum(w for w in wins)
    gl = abs(sum(p for p in pnls if p < 0))
    m["profit_factor"] = float(gw / gl) if gl > 0 else (float("inf") if gw > 0 else 0.0)
    return m


def _load_old_engine():
    """把基线 commit 的 engine.py 加载为独立模块（不改工作树）。"""
    src = subprocess.run(["git", "show", f"{BASELINE}:aiq/backtest/engine.py"],
                         cwd=str(ROOT), capture_output=True, text=True,
                         check=True).stdout
    mod = types.ModuleType("baseline_engine")
    mod.__file__ = "<git:baseline_engine>"
    sys.modules["baseline_engine"] = mod
    exec(compile(src, "baseline_engine.py", "exec"), mod.__dict__)  # noqa: S102
    mod.compute_metrics = old_formula      # 旧引擎 + 旧指标公式 = 修复前
    return mod


# --------------------------------------------------------------------------- #
# 构造数据
# --------------------------------------------------------------------------- #
def _dates(n=N_DAYS):
    return pd.bdate_range("2024-01-02", periods=n).strftime("%Y-%m-%d").tolist()


def _bars(dates):
    """确定性伪随机价格路径（日波动 ~1.2%，年化 ~19%；8 只组合波动 ~7%）。"""
    out = {}
    for k, sym in enumerate(SYMS):
        rng = np.random.default_rng(1000 + k)
        px = 10.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.012, size=len(dates)))
        px = np.round(px, 4)
        out[sym] = pd.DataFrame({
            "symbol": sym, "trade_date": dates, "open": px,
            "close": px * (1.0 + rng.normal(0.0, 0.002, size=len(dates))),
            "high": px * 1.02, "low": px * 0.98,
            "limit_up": px * 1.5, "limit_down": px * 0.5, "suspended": 0})
    out["000300"] = pd.DataFrame({
        "symbol": "000300", "trade_date": dates,
        "open": np.full(len(dates), 4000.0),
        "close": 4000.0 * (1.0003 ** np.arange(len(dates))),
        "high": 4100.0, "low": 3900.0, "limit_up": None, "limit_down": None,
        "suspended": 0})
    return out


def _signals(dates, pf, rotate=TOP_K, top_k=TOP_K, every=1):
    """每 every 天一个 dict 信号；候选轮换（全新）。

    held_scores 由上一期持仓反推：回放里被"已持仓不加仓"降级的持仓不会进入
    active recs（= 不在当日 top-k），其 final_score 落在池外档（0.5）——这里
    等价构造为 0.5，保证"满仓 + 候选全新"时新候选严格优于持仓。
    """
    days = [i for i in range(WARMUP_END, len(dates)) if (i - WARMUP_END) % every == 0]
    sig, prev = {}, None
    for i in days:
        start = ((i - WARMUP_END) // every * rotate) % len(SYMS)
        cands = [SYMS[(start + j) % len(SYMS)] for j in range(top_k)]
        recs = [(s, 0.90 - 0.01 * j) for j, s in enumerate(cands)]
        sig[dates[i]] = {"recs": recs, "position_frac": pf,
                         "max_positions": TOP_K, "max_frac": 0.15,
                         "held_scores": {s: 0.50 for s in (prev or [])}}
        prev = cands
    return sig


def _run(run_bt, pf, every=1):
    dates = _dates()
    bars = _bars(dates)
    cfg = {"backtest": {"initial_capital": 1_000_000.0, "commission_rate": 0.00025,
                        "min_commission": 5.0, "stamp_tax_rate": 0.0005,
                        "transfer_fee_rate": 0.00001, "slippage": 0.001},
           "risk_rules": {"enabled": False}}
    sig = _signals(dates, pf, every=every)
    res = run_bt(cfg, sig, bars, benchmark=bars["000300"], top_k=TOP_K,
                 trade_dates=dates, max_position=0.3)
    eq = np.asarray(res.equity_curve, dtype=float)
    d = np.abs(np.diff(eq))
    nz = np.nonzero(d > 1e-9)[0]
    flat = int(nz[0]) + 1 if len(nz) else 0
    _bc = np.asarray(res.benchmark_curve, dtype=float) if res.benchmark_curve else None
    _w = int(getattr(res, "warmup_days", 0) or 0)
    snaps = res.positions_by_date
    return {
        "n_trades": len(res.trades),
        "n_buy": sum(1 for t in res.trades if t["side"] == "buy"),
        "n_sell": sum(1 for t in res.trades if t["side"] == "sell"),
        "zero_position_days": sum(1 for s in snaps if not any(q > 0 for q in s.values())),
        "max_positions_seen": max((len([q for q in s.values() if q > 0]) for s in snaps),
                                  default=0),
        "flat_prefix_points": flat,
        "curve_points": len(eq),
        "first_trade": str(res.trades[0]["ts"]) if res.trades else None,
        "warmup_days": getattr(res, "warmup_days", None),
        "metrics": dict(res.metrics),
        "legacy_formula_on_new_curve": old_formula(eq, res.trades, _bc),
        # 隔离两个因素：旧公式 + 剔除 warmup（只差公式）/ 新公式 + 剔除 warmup（修复后）
        "legacy_formula_effective": old_formula(eq[_w:], res.trades) if _w else None,
    }


def main(tag: str):
    if tag == "before":
        run_bt = _load_old_engine().run_backtest
        note = f"基线 commit {BASELINE} 的 engine.py（git show 加载）+ 旧指标公式"
    else:
        from aiq.backtest.engine import run_backtest as run_bt  # noqa: PLW2901
        note = "工作树当前 engine.py + 新指标公式"
    res = {"mode": tag, "note": note,
           "dataset": {"days": N_DAYS, "warmup_end": WARMUP_END,
                       "signals_from": _dates()[WARMUP_END], "symbols": len(SYMS),
                       "top_k": TOP_K},
           "A_bear_pf_0.03": _run(run_bt, 0.03, every=5),
           "B_full_new_candidates": _run(run_bt, 0.08, every=1)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    for k, v in res.items():
        if not isinstance(v, dict) or "metrics" not in v:
            continue
        m, lm = v["metrics"], v["legacy_formula_on_new_curve"]
        print(f"\n== {k} ==")
        print(f"  成交 {v['n_trades']}（买 {v['n_buy']} / 卖 {v['n_sell']}）"
              f"  净持仓归零日 {v['zero_position_days']}  最大持仓 {v['max_positions_seen']}"
              f"  曲线 {v['curve_points']} 点 / 平盘前缀 {v['flat_prefix_points']}"
              f"  首笔 {v['first_trade']}  warmup={v['warmup_days']}")
        for nick, mm in (("修复后口径", m),
                         ("旧公式·含warmup", lm),
                         ("旧公式·剔除warmup", v.get("legacy_formula_effective"))):
            if not mm:
                continue

            def g(key):
                val = mm.get(key)
                return val if val is not None else float("nan")
            print(f"  [{nick}] 总收益 {g('total_return'):.2%} 年化 {g('annual_return'):.2%} "
                  f"波动 {g('annual_vol'):.2%} 夏普 {g('sharpe'):.2f} "
                  f"回撤 {g('max_drawdown'):.2%} 回撤日 {mm.get('max_drawdown_date')} "
                  f"eff={mm.get('effective_start')}/{mm.get('effective_days')}d"
                  f" status={mm.get('metrics_status')}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "after")
