# -*- coding: utf-8 -*-
"""审计用探针：上下文特征对齐 / 估值 ffill 窗口 / 列集冲突（只读生产库）。"""
from __future__ import annotations

import sqlite3
import sys
from datetime import time as dtime

import numpy as np
import pandas as pd

DB = "E:/aiq-portable/data/aiq.db"
sys.path.insert(0, "E:/ai-quant")


def log(*a):
    print(*a, flush=True)


def q(sql, params=()):
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(sql, params).fetchall()]
    finally:
        con.close()


from aiq.features.pipeline import (_add_market_state, _add_snapshot_features,
                                  _add_valuation, _neutralize_snapshot_features,
                                  build_market_state)

log("=" * 70)
log("探针 1：build_market_state 键日期 vs 特征行日期（实盘盘中口径）")
log("=" * 70)
idx = pd.DataFrame(q("""SELECT trade_date, close FROM daily_bar
                        WHERE symbol='000300' AND data_version='v1'
                          AND trade_date >= '2025-01-01' ORDER BY trade_date"""))
idx["close"] = pd.to_numeric(idx["close"])
idx["trade_date"] = pd.to_datetime(idx["trade_date"])
log("指数末日:", idx["trade_date"].max().date(), " 行数:", len(idx))

# 实盘：快照无 ts 列（provider.spot_snapshot 输出），asof_date = ctx.now.date()
snap = pd.DataFrame({"symbol": ["600000", "600001"], "price": [10.0, 20.0],
                     "change_pct": [1.0, -1.0], "turnover_rate": [1.0, 2.0]})
log("快照列:", list(snap.columns), " → 'ts' in cols =", "ts" in snap.columns)

FEATURE_DATE = "2026-09-29"     # 实盘盘中：特征行日期 = 数据末日
TODAY = "2026-09-30"            # 实盘盘中：ctx.now.date()（asof_date 传入值）
ms_live = build_market_state(idx[["trade_date", "close"]], snapshot=snap,
                             asof_date=TODAY)
log("实盘 ms 中今日键存在:", TODAY in ms_live, " 今日内容:", ms_live.get(TODAY))
log("实盘 ms 中特征日键内容:", ms_live.get(FEATURE_DATE))
df = pd.DataFrame({"symbol": ["600000"], "date": [FEATURE_DATE]})
out = _add_market_state(df.copy(), ms_live)
log("实盘 _add_market_state 结果:")
log(out[["date"] + [c for c in out.columns if c.startswith("f_mkt_")]].to_string(index=False))

# 训练：无快照、全市场日线
bars_map = {}
for s in ("600000", "600001", "600002"):
    bars_map[s] = pd.DataFrame({
        "trade_date": pd.to_datetime(["2026-09-25", "2026-09-26", "2026-09-29"]),
        "close": [10.0, 10.5, 11.0]})
ms_train = build_market_state(idx[["trade_date", "close"]], bars_by_symbol=bars_map)
log("训练 ms 特征日内容:", ms_train.get(FEATURE_DATE))
out2 = _add_market_state(df.copy(), ms_train)
log("训练 _add_market_state 结果:")
log(out2[["date"] + [c for c in out2.columns if c.startswith("f_mkt_")]].to_string(index=False))

log("")
log("=" * 70)
log("探针 2：daily_valuation pe_ttm/pb_mrq 观测间隔（决定 ffill 与 10 日窗口冲突）")
log("=" * 70)
val = pd.DataFrame(q("""SELECT symbol, trade_date, pe_ttm, pb_mrq, ps_ttm, market_cap
                        FROM daily_valuation WHERE trade_date >= '2024-01-01'
                          AND data_version='v1'"""))
for c in ("pe_ttm", "pb_mrq", "ps_ttm", "market_cap"):
    val[c] = pd.to_numeric(val[c], errors="coerce")
val["trade_date"] = pd.to_datetime(val["trade_date"])
log("行数", len(val), "符号", val.symbol.nunique())
for c in ("pe_ttm", "pb_mrq", "ps_ttm", "market_cap"):
    obs = val[val[c].notna()].sort_values(["symbol", "trade_date"])
    gaps = obs.groupby("symbol")["trade_date"].diff().dt.days.dropna()
    if len(gaps):
        log(f"  {c:12s} 观测 {len(obs):8d} 行, 相邻观测间隔(天) "
            f"p50={gaps.median():.1f} p90={gaps.quantile(.9):.1f} "
            f"p99={gaps.quantile(.99):.1f} max={gaps.max():.0f} "
            f"| >10天占比 {(gaps>10).mean():.1%}")

log("")
log("=" * 70)
log("探针 3：10 自然日窗口内 ffill 能覆盖多少 (symbol,date)？")
log("=" * 70)
# 对最近 120 个交易日的全部 (symbol,date)，检查"最近一次 pe_ttm 观测距今天数"
dates = sorted(val["trade_date"].unique())[-120:]
sub = val[val["trade_date"].isin(dates)]
for c in ("pe_ttm", "pb_mrq", "market_cap"):
    obs = val[val[c].notna()][["symbol", "trade_date"]].copy()
    obs["v"] = 1.0
    panel = sub[["symbol", "trade_date"]].merge(obs, on=["symbol", "trade_date"],
                                                how="left")
    panel = panel.sort_values(["symbol", "trade_date"])
    # 用 asof 反查：每个 (sym,date) 最近一次 v 非空的日期
    obs2 = obs.sort_values(["symbol", "trade_date"])
    last_date = []
    for sym, g in panel.groupby("symbol", sort=False):
        o = obs2[obs2.symbol == sym]
        if o.empty:
            continue
        pos = np.searchsorted(o["trade_date"].values, g["trade_date"].values,
                              side="right") - 1
        lag = np.where(pos >= 0,
                       (g["trade_date"].values
                        - o["trade_date"].values[np.clip(pos, 0, len(o) - 1)])
                       / np.timedelta64(1, "D"), np.nan)
        last_date.append(pd.Series(lag, index=g.index))
    if not last_date:
        continue
    lag = pd.concat(last_date).sort_index()
    log(f"  {c:12s} 有最近观测的比例 {lag.notna().mean():.1%}")
    log(f"     滞后天数分布 p50={lag.median():.0f} p90={lag.quantile(.9):.0f} "
        f"| **>10 天 = {(lag > 10).mean():.1%}**  ← 实盘 10 日窗口内 ffill 不到")

log("")
log("=" * 70)
log("探针 4：_add_valuation 覆盖 f_market_cap_log（基本面同名列是否被清空）")
log("=" * 70)
df = pd.DataFrame({"symbol": ["600000"], "date": ["2026-09-29"],
                   "f_market_cap_log": [22.5], "f_pe": [12.0]})
out = _add_valuation(df.copy(), None)
log("无估值数据时 f_market_cap_log:", out["f_market_cap_log"].tolist(),
    "（原始基本面值 22.5 被 init-NaN 覆盖 =", out["f_market_cap_log"].iloc[0] != 22.5, "）")

log("")
log("=" * 70)
log("探针 5：_neutralize_snapshot_features 的截面口径（universe 子集 vs 全市场）")
log("=" * 70)
d = pd.DataFrame({"symbol": list("ABCD"), "date": ["2026-09-29"] * 4,
                  "f_change_pct_today": [5.0, -1.0, 2.0, -6.0]})
log("全 4 只中性化:", _neutralize_snapshot_features(d.copy())["f_change_pct_today"].tolist())
log("仅 A/B 两只:", _neutralize_snapshot_features(d.head(2).copy())["f_change_pct_today"].tolist(),
    " ← 同一只股票的值随 universe 构成变化")

log("")
log("=" * 70)
log("探针 6：f_cu_mom_* 广播行业在真实 industry_map 中的股票占比")
log("=" * 70)
inst = pd.DataFrame(q("SELECT symbol, industry FROM instrument WHERE industry IS NOT NULL"))
CU = ("有色金属", "工业金属", "能源金属", "小金属", "有色冶炼", "金属新材料")
for name in CU:
    n = int((inst["industry"] == name).sum())
    log(f"  {name:8s} n={n:4d}")
tot = int(inst["industry"].isin(CU).sum())
log(f"  合计 {tot} / {len(inst)} = {tot/len(inst):.4%}"
    f"   （dropna_cols 对 f_cu_mom_* 的门槛 = 0.05 → "
    f"{'保留' if tot/len(inst) >= 0.05 else '剔除'}）")

log("")
log("=" * 70)
log("探针 7：fundamental 结构性空字段（决定对应特征恒 NaN）")
log("=" * 70)
for c in ("pe", "pb", "roe", "net_profit_yoy", "revenue_yoy", "dividend_yield",
          "market_cap"):
    n = q(f"SELECT COUNT({c}) n FROM fundamental WHERE data_version='v1'")[0]["n"]
    log(f"  fundamental.{c:16s} 非空 {n}")
log("")
log("=" * 70)
log("探针 8：fundamental 中混入的每日估值行（announce_date 分布）")
log("=" * 70)
rows = q("""SELECT substr(announce_date,1,7) m, COUNT(*) n,
                   SUM(CASE WHEN roe IS NOT NULL THEN 1 ELSE 0 END) roe
            FROM fundamental WHERE data_version='v1'
            GROUP BY m ORDER BY m DESC LIMIT 8""")
for r in rows:
    log("  ", r)
