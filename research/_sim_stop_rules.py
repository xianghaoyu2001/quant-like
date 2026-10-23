# -*- coding: utf-8 -*-
"""按真实逐日路径模拟现有止盈止损规则（只读），回答"这套规则符合逻辑吗"。

规则顺序与 aiq/portfolio/rules.py 一致（每日收盘检查）：
  1) 时间止损：days_held >= time_stop_days
  2) 成本止损：close/avg_cost-1 <= -stop_loss_pct
  3) 移动止盈（仅浮盈时）：dyn = max(0.05, trail*(1-min(pnl,0.4)))，close/peak-1 <= -dyn
  4) 均线止损：close < MA(period) 且 MA 未下行（>= prev*0.995）且 days_held>=2
  5) 到期平仓（h 个交易日后按收盘）

入场：T+1 开盘（与训练标签同口径）；出场：触发日收盘。
对比：两套现役参数 vs 只持有到期（无风控）vs 更宽/更紧的止损。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore

H = 20
cfg = load_config()
store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])

recs = pd.DataFrame(store.query(
    "SELECT symbol, substr(ts,1,10) date, ref_price, profile FROM recommendation "
    "WHERE action='buy' AND ref_price IS NOT NULL ORDER BY ts"))
print(f"历史买入推荐 {len(recs)} 条")

# 预算 MA（需要入场前历史，多取 60 根）
bars_cache: dict[str, pd.DataFrame] = {}


def get_bars(sym: str) -> pd.DataFrame:
    if sym not in bars_cache:
        b = pd.DataFrame(store.query(
            "SELECT trade_date, open, high, low, close FROM daily_bar "
            "WHERE symbol=? AND data_version='v1' ORDER BY trade_date", (sym,)))
        for c in ("open", "high", "low", "close"):
            b[c] = pd.to_numeric(b[c], errors="coerce")
        bars_cache[sym] = b
    return bars_cache[sym]


def simulate(b: pd.DataFrame, i0: int, entry: float, rules: dict) -> tuple[float, str, int]:
    """从 i0（入场日索引）开始逐日检查，返回 (收益率, 原因, 持有天数)。"""
    sl = rules.get("stop_loss_pct", 0)
    trail = rules.get("trailing_stop_pct", 0)
    ma_p = rules.get("ma_stop_period", 0)
    tsp = rules.get("time_stop_days", H)
    peak = entry
    n = len(b)
    for k in range(0, min(H + 1, n - i0)):
        j = i0 + k
        c = b["close"].iloc[j]
        if not np.isfinite(c) or c <= 0:
            continue
        peak = max(peak, b["high"].iloc[j] if np.isfinite(b["high"].iloc[j]) else c)
        held = k + 1
        ret = c / entry - 1
        if held >= tsp:
            return ret, "time_stop", held
        if sl > 0 and ret <= -sl:
            return ret, "stop_loss", held
        if trail > 0 and c > entry:
            pnl = c / entry - 1
            dyn = max(0.05, trail * (1.0 - min(max(pnl, 0.0), 0.4)))
            if c / peak - 1 <= -dyn:
                return ret, "trailing", held
        if ma_p > 0 and held >= 2 and j >= ma_p:
            # ma_only_if_loss=True：仅当该笔仍浮亏时才用均线止损。
            # 现役实现没有这个条件 → 一只已经 +15% 的股票只要收盘跌破 MA10
            # 就被卖掉，等于用趋势过滤器截断赢家（实测这是主要收益破坏源）。
            if rules.get("ma_only_if_loss") and c >= entry:
                pass
            else:
                ma = b["close"].iloc[j - ma_p + 1:j + 1].mean()
                ma_prev = b["close"].iloc[j - ma_p:j].mean()
                if np.isfinite(ma) and np.isfinite(ma_prev) and c < ma \
                        and ma >= ma_prev * 0.995:
                    return ret, "ma_stop", held
    j = min(i0 + H, n - 1)
    return b["close"].iloc[j] / entry - 1, "expire", H


PARAMS = {
    "科创现役 (-12%/15%/MA10/20d)": dict(stop_loss_pct=0.12, trailing_stop_pct=0.15,
                                       ma_stop_period=10, time_stop_days=H),
    "主板现役 (-8%/10%/MA20/20d)": dict(stop_loss_pct=0.08, trailing_stop_pct=0.10,
                                      ma_stop_period=20, time_stop_days=H),
    "无风控（只持有到期）": dict(stop_loss_pct=0, trailing_stop_pct=0,
                           ma_stop_period=0, time_stop_days=H),
    "更宽 (-15%/20%/MA20)": dict(stop_loss_pct=0.15, trailing_stop_pct=0.20,
                              ma_stop_period=20, time_stop_days=H),
    # ---- 修正方案 A：均线止损只在浮亏时生效（保留"跌破趋势割亏损"，不截断赢家）
    "A 科创+MA仅浮亏": dict(stop_loss_pct=0.12, trailing_stop_pct=0.15,
                         ma_stop_period=10, time_stop_days=H, ma_only_if_loss=True),
    "A 主板+MA仅浮亏": dict(stop_loss_pct=0.08, trailing_stop_pct=0.10,
                         ma_stop_period=20, time_stop_days=H, ma_only_if_loss=True),
    # ---- 修正方案 B：关掉均线止损，只留 成本止损+移动止盈+时间止损
    "B 科创无均线止损": dict(stop_loss_pct=0.12, trailing_stop_pct=0.15,
                        ma_stop_period=0, time_stop_days=H),
    "B 主板无均线止损": dict(stop_loss_pct=0.08, trailing_stop_pct=0.10,
                        ma_stop_period=0, time_stop_days=H),
}

res: dict[str, list] = {k: [] for k in PARAMS}
reasons: dict[str, dict] = {k: {} for k in PARAMS}
n_used = 0
for _, r in recs.iterrows():
    b = get_bars(r["symbol"])
    if b.empty:
        continue
    idx = b.index[b["trade_date"].astype(str) >= str(r["date"])]
    if len(idx) == 0:
        continue
    iT = int(idx[0])
    i0 = iT + 1                                  # T+1 入场
    if i0 >= len(b):
        continue
    entry = b["open"].iloc[i0]
    if not np.isfinite(entry) or entry <= 0:
        continue
    if len(b) - i0 < H + 1:                      # 需要完整持有窗口
        continue
    n_used += 1
    for name, prm in PARAMS.items():
        ret, why, held = simulate(b, i0, float(entry), prm)
        res[name].append(ret)
        reasons[name][why] = reasons[name].get(why, 0) + 1

print(f"可完整评估 {n_used} 笔（要求入场后满 20 个交易日）\n")
print(f"{'参数组':32s}{'均值':>9}{'中位':>9}{'胜率':>7}{'亏损尾部p10':>12}")
print("-" * 72)
for name in PARAMS:
    s = pd.Series(res[name]).dropna()
    if s.empty:
        continue
    print(f"{name:32s}{s.mean():>8.2%}{s.median():>9.2%}"
          f"{(s>0).mean():>7.0%}{s.quantile(0.10):>12.2%}")

print("\n== 退出原因分布")
for name in PARAMS:
    tot = sum(reasons[name].values()) or 1
    parts = "  ".join(f"{k}={v}({v/tot:.0%})" for k, v in
                      sorted(reasons[name].items(), key=lambda x: -x[1]))
    print(f"  {name:32s} {parts}")

print("\n== 逐对比较（同一批交易，配对差）")
base = pd.Series(res["无风控（只持有到期）"])
for name in PARAMS:
    if name.startswith("无风控"):
        continue
    s = pd.Series(res[name])
    diff = (s - base).dropna()
    if diff.empty:
        continue
    t = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))) if diff.std(ddof=1) > 0 else 0
    print(f"  {name:32s} 相对无风控 {diff.mean():+.2%}/笔  t={t:+.2f}  "
          f"胜出 {(diff>0).mean():.0%}  改善>1% 的占 {(diff>0.01).mean():.0%}")
