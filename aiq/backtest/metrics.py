"""回测/模拟盘绩效指标。

口径修复（2026-10-22 审计 D：P1-5 warmup 平盘段 / P1-6 夏普与回撤日期）：

1. **剔除 warmup**：`bt_data.prepare_bt_data` 会多加载 200 天预热数据，引擎的
   `trade_dates` 覆盖整段 → 净值曲线前缀是一段"全现金平盘"（生产 380 点里 133 点
   = 35%）。平盘段把年化稀释约 1.4 倍、波动稀释约 0.6 倍，且让任何 run 之间、
   参数之间的比较失效。`warmup_days`/`dates` 由引擎按"首个成交日"自动给出，
   指标只在有效交易窗口上计算；结果报 `effective_start` / `effective_end` /
   `effective_days` / `warmup_days`。
2. **夏普 = 算术日超额均值口径**：`mean(rets - rf_daily) / std(rets - rf_daily,
   ddof=1) * sqrt(252)`。旧实现是 `(几何 CAGR - rf) / 年化波动`，两者混用，
   生产实测偏差最高 119% 且**翻转符号**（-0.13 → +0.03）。
3. **年化单独算（几何），与夏普解耦**；窗口 < `min_annualize_days`（默认 60
   交易日）时**不出年化/波动/夏普**（键缺失，避免 4 天数据外推到 252 天爆炸），
   改在 `metrics_status` 里标注。
4. `max_drawdown_date` 存 **ISO 日期字符串**（旧实现是数组下标，写进
   `metrics_json` 后无法解读）。
"""

from __future__ import annotations

import math

import numpy as np

TRADING_DAYS = 252
MIN_ANNUALIZE_DAYS = 60


def _iso(v) -> str | None:
    """日期规整为 YYYY-MM-DD（容忍 Timestamp/datetime64/字符串）。"""
    if v is None:
        return None
    s = str(v)
    return s[:10] if len(s) >= 10 else (s or None)


def compute_metrics(equity: np.ndarray, trades: list[dict],
                    benchmark: np.ndarray | None = None,
                    rf: float = 0.02,
                    warmup_days: int = 0,
                    dates: list[str] | None = None,
                    min_annualize_days: int = MIN_ANNUALIZE_DAYS) -> dict:
    """equity/benchmark 为等间隔净值序列（首值为初始资金/基准初值）。

    warmup_days: 曲线开头需要剔除的预热点数（引擎按首个成交日自动计算；
        `0` = 不剔除，兼容旧调用）。
    dates: 与 equity 等长的日期序列（ISO）——用于把回撤日、有效窗口起点落成日期。
    min_annualize_days: 有效窗口少于此交易日数时不出年化/波动/夏普。
    rf: 年化无风险利率（按 rf/252 折算日频超额）。
    """
    m: dict = {}
    equity = np.asarray(equity, dtype=float)
    bench = np.asarray(benchmark, dtype=float) if benchmark is not None else None
    dates_arr = list(dates) if dates is not None else None

    if len(equity) < 2:
        # 曲线不足两点：只报基准（0 信号/空曲线路径仍要能对照基准涨跌）
        if bench is not None and len(bench) >= 2:
            m["benchmark_return"] = float(bench[-1] / bench[0] - 1)
        return m

    n_total = len(equity)
    if dates_arr is not None and len(dates_arr) != n_total:
        dates_arr = None  # 长度不一致：宁可不报日期，也不要错位

    # ---- 剔除 warmup：保留 ≥2 个点（否则无法算任何收益）----
    warmup = max(0, int(warmup_days or 0))
    if warmup >= n_total - 1:
        warmup = max(0, n_total - 2)
    eff = equity[warmup:]
    eff_dates = dates_arr[warmup:] if dates_arr is not None else None

    m["warmup_days"] = warmup
    m["total_days"] = n_total - 1
    m["effective_days"] = len(eff) - 1
    m["effective_start"] = _iso(eff_dates[0]) if eff_dates else None
    m["effective_end"] = _iso(eff_dates[-1]) if eff_dates else None

    # ---- 基准：与策略同窗口（长度一致才切，否则按原序列）----
    bench_eff = bench
    if bench is not None:
        if len(bench) == n_total and warmup:
            bench_eff = bench[warmup:]
        if len(bench_eff) >= 2:
            m["benchmark_return"] = float(bench_eff[-1] / bench_eff[0] - 1)

    rets = np.diff(eff) / eff[:-1]
    rets = rets[np.isfinite(rets)]
    m["total_return"] = float(eff[-1] / eff[0] - 1)

    # ---- 年化/波动/夏普：只对足够长的有效窗口出数 ----
    if len(rets) >= max(2, int(min_annualize_days)):
        n_years = len(rets) / float(TRADING_DAYS)
        m["annual_return"] = float((eff[-1] / eff[0]) ** (1.0 / n_years) - 1.0)
        m["annual_vol"] = float(np.std(rets, ddof=1) * math.sqrt(TRADING_DAYS))
        # 夏普：算术日超额均值口径（与年化 CAGR 解耦，别混用）
        rf_daily = rf / float(TRADING_DAYS)
        excess = rets - rf_daily
        sd = float(np.std(excess, ddof=1))
        if sd > 1e-12:
            m["sharpe"] = float(np.mean(excess) / sd * math.sqrt(TRADING_DAYS))
    else:
        m["metrics_status"] = (
            f"short_window: {len(rets)} 交易日 < {int(min_annualize_days)}"
            "，不出年化/波动/夏普（防短窗口外推爆炸）")

    # ---- 回撤：回撤日存 ISO 日期 ----
    peak = np.maximum.accumulate(eff)
    dd = eff / peak - 1.0
    m["max_drawdown"] = float(dd.min())
    dd_i = int(np.argmin(dd))
    m["max_drawdown_date"] = _iso(eff_dates[dd_i]) if eff_dates else None

    pnls = [t.get("pnl") for t in trades if t.get("pnl") is not None]
    wins = [p for p in pnls if p > 0]
    m["n_trades"] = len(trades)
    m["win_rate"] = float(len(wins) / len(pnls)) if pnls else 0.0
    m["avg_pnl"] = float(np.mean(pnls)) if pnls else 0.0
    gross_win = sum(w for w in wins)
    gross_loss = abs(sum(p for p in pnls if p < 0))
    m["profit_factor"] = float(gross_win / gross_loss) if gross_loss > 0 else (
        float("inf") if gross_win > 0 else 0.0)

    if bench_eff is not None and len(bench_eff) == len(eff):
        if "total_return" in m and "benchmark_return" in m:
            m["excess_return"] = m["total_return"] - m["benchmark_return"]
    return m
