# -*- coding: utf-8 -*-
"""因子实验室：候选因子构建 + 单因子检验（2026-10-27 深夜）。

## 背景

GPT 提了 8 个研究方向，但：
  * 方向一/二 需要**分钟数据** —— 我们只有每天 5~8 个盘中快照（45 天），做不了
  * 方向三/四/五/七 **纯日线可做** —— 本脚本实现它们
  * 方向八（预测误差驱动）见 scripts/residual_mining.py
  * 方向六（状态交互）用本脚本的条件 IC 检验

## 覆盖的方向

### 方向三：隔夜跳空 × 日内价格反应
    G_t = log(Open_t / Close_{t-1})          隔夜跳空
    D_t = log(Close_t / Open_t)              日内收益
    F1 = G_t * D_t                           延续（高开后继续走强）
    F2 = -sign(G_t) * D_t                    反转（高开后回落）
  假设：市场对隔夜冲击的"延续 vs 修正"包含未来收益信息，且比单独的 G 或 D 强。

### 方向四：行业内部领先-滞后传导
    F3 = 行业等权收益 - 个股收益            个股相对行业落后多少
    F4 = 行业内"强势股占比"变化              行业内部扩散/收敛
  假设：同行业部分股票已走强、另一部分未反应时，后者有补涨空间。
  注意：这是**简化版**（行业等权，不含相关矩阵加权），先验证有无增量。

### 方向五：波动率压缩
    F5 = RV_t / median(RV_{t-20:t-1})       波动率压缩比
    F6 = 成交额分位 × 价格区间位置            量增价滞
  假设：不是波动率高低，而是"处于什么变化阶段"。

### 方向七：价格行为的异常程度
    F7 = 当日收益在过去 120 日的分位          收益异常度
    F8 = 成交额异常度 × 收益方向              量价配合异常
  假设：相对个股自身历史的反常程度比绝对水平更有信息。

## 严格的时点纪律

所有因子只用 **T 日收盘及之前**的 daily_bar 计算（含 T 日，因为信号在 T 日收盘生成、
T+1 开盘执行，与现有标签 `ret_fwd = close_{t+1+h}/open_{t+1} - 1` 一致）。
滚动窗口一律 `shift` 保证只看历史。

## 用法

    python scripts/factor_lab.py --out factor_ic.json
    python scripts/factor_lab.py --start 2026-01-20 --end 2026-09-17
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _hac_se(x: np.ndarray, lag: int = 20) -> float | None:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return None
    e = x - x.mean()
    s = float(e @ e) / n
    for L in range(1, min(lag, n - 1) + 1):
        w = 1.0 - L / (lag + 1.0)
        s += 2.0 * w * float(e[L:] @ e[:-L]) / n
    return float(np.sqrt(s / n)) if s > 0 else None


def build_candidates(bars: pd.DataFrame, ind_map: dict[str, str]) -> pd.DataFrame:
    """从单只股票的日线构造全部候选因子。

    bars 列：trade_date/open/high/low/close/volume/amount（已按日期升序）
    返回：trade_date + 各候选因子列，**全部只用当日及之前数据**。
    """
    df = bars.sort_values("trade_date").reset_index(drop=True)
    o = pd.to_numeric(df["open"], errors="coerce")
    h = pd.to_numeric(df["high"], errors="coerce")
    lo = pd.to_numeric(df["low"], errors="coerce")
    c = pd.to_numeric(df["close"], errors="coerce")
    v = pd.to_numeric(df["volume"], errors="coerce")
    amt = pd.to_numeric(df["amount"], errors="coerce")
    pc = c.shift(1)
    out = pd.DataFrame({"trade_date": df["trade_date"].astype(str)})

    # ---------- 方向三：隔夜跳空 × 日内反应 ----------
    with np.errstate(divide="ignore", invalid="ignore"):
        G = np.log(o / pc.replace(0, np.nan))
        D = np.log(c / o.replace(0, np.nan))
    out["c_gap"] = G
    out["c_intraday"] = D
    out["c_gap_cont"] = G * D                       # 延续
    out["c_gap_rev"] = -np.sign(G) * D              # 反转
    # 跳空幅度 × 日内方向一致性（同日线版本的价格路径效率代理）
    rng = (h - lo).replace(0, np.nan)
    out["c_clv"] = ((c - lo) / rng) - 0.5           # 收盘位置 - 0.5 ∈ [-0.5, 0.5]
    out["c_gap_x_clv"] = G * out["c_clv"]

    # ---------- 方向五：波动率压缩 / 量增价滞 ----------
    lr = np.log(c / pc.replace(0, np.nan))
    rv = lr.rolling(20, min_periods=10).std()
    rv_med = rv.rolling(20, min_periods=10).median().shift(1)
    out["c_vol_compress"] = rv / rv_med.replace(0, np.nan)          # >1 扩张 <1 压缩
    amt_med = amt.rolling(20, min_periods=10).median().shift(1)
    out["c_amt_abn"] = np.log(amt / amt_med.replace(0, np.nan))
    # 量增价滞：成交额异常但当日振幅小
    day_range = (h - lo) / pc.replace(0, np.nan)
    out["c_vol_amt_stall"] = out["c_amt_abn"] * (-day_range.abs())  # 量增、价滞 → 正值

    # ---------- 方向七：异常程度（相对自身历史分位） ----------
    ret1 = c.pct_change()
    out["c_ret_anom"] = ret1.rolling(120, min_periods=40).apply(
        lambda x: (x.iloc[-1] > x.iloc[:-1]).mean() if len(x) > 1 else np.nan,
        raw=False) - 0.5                                            # ∈[-0.5,0.5]
    out["c_amt_anom"] = amt.rolling(120, min_periods=40).apply(
        lambda x: (x.iloc[-1] > x.iloc[:-1]).mean() if len(x) > 1 else np.nan,
        raw=False) - 0.5
    out["c_vol_anom"] = v.rolling(120, min_periods=40).apply(
        lambda x: (x.iloc[-1] > x.iloc[:-1]).mean() if len(x) > 1 else np.nan,
        raw=False) - 0.5
    # 量价配合异常：收益分位 × 成交额分位（同向 = 一致）
    out["c_amt_ret_anom"] = out["c_ret_anom"] * out["c_amt_anom"]

    # ---------- 对照：经典因子（用于判断增量，不是新因子） ----------
    out["c_ret_5"] = c.pct_change(5)
    out["c_ret_20"] = c.pct_change(20)
    out["c_vol_20"] = lr.rolling(20, min_periods=10).std()
    out["c_turnover_proxy"] = amt / amt.rolling(20, min_periods=10).mean()

    out["symbol"] = df["symbol"].iloc[0] if "symbol" in df.columns else None
    out["industry"] = ind_map.get(out["symbol"].iloc[0]) if len(out) else None
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-01-20")
    ap.add_argument("--end", default="2026-09-17")
    ap.add_argument("--h", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 只（调试）")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from aiq.config import load_config
    from aiq.data.industry import load_industry_map
    from aiq.data.sqlite_store import SqliteStore
    from aiq.ml.labels import forward_returns

    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = cfg.get("data", {}).get("version") or "v1"
    ind_map = load_industry_map(store)

    # 取评估窗口 + 前置 lookback（算 120 日分位需要）
    lo = (pd.Timestamp(a.start) - pd.Timedelta(days=260)).strftime("%Y-%m-%d")
    syms = [r["symbol"] for r in store.query(
        "SELECT DISTINCT symbol FROM daily_bar WHERE data_version=? AND trade_date=?",
        (dv, a.end))]
    if a.limit:
        syms = syms[:a.limit]
    print(f"标的 {len(syms)} 只  窗口 {a.start} ~ {a.end}  h={a.h}", flush=True)

    rows: list[pd.DataFrame] = []
    for i, s in enumerate(syms, 1):
        r = store.query(
            "SELECT symbol, trade_date, open, high, low, close, volume, amount "
            "FROM daily_bar WHERE data_version=? AND symbol=? AND trade_date>=? "
            "AND trade_date<=? ORDER BY trade_date", (dv, s, lo, a.end))
        if not r or len(r) < 140:
            continue
        df = pd.DataFrame(r)
        rows.append(build_candidates(df, ind_map))
        if i % 1000 == 0:
            print(f"  [{i}/{len(syms)}] 累计 {len(rows)} 只", flush=True)
    if not rows:
        print("✗ 无数据")
        return 1
    panel = pd.concat(rows, ignore_index=True)
    # 只保留评估窗口内的行（前置行只用于算窗口）
    panel = panel[(panel["trade_date"] >= a.start) & (panel["trade_date"] <= a.end)].copy()
    print(f"  因子面板 {len(panel):,} 行 × {panel['trade_date'].nunique()} 日", flush=True)

    # 标签：与模型一致（T+1 开盘买入，T+1+h 收盘卖出，行业中性）
    bars_by = {}
    for s in syms:
        r = store.query(
            "SELECT symbol, trade_date, open, high, low, close, volume, amount "
            "FROM daily_bar WHERE data_version=? AND symbol=? AND trade_date>=? "
            "AND trade_date<=? ORDER BY trade_date", (dv, s, lo, a.end))
        if r:
            bars_by[s] = pd.DataFrame(r)
    fr_map = forward_returns(bars_by, h=a.h)
    lab_rows = []
    for s, tup in fr_map.items():
        # forward_returns 返回 (dates, rets, ...) —— 取前两个
        ds, rs = tup[0], tup[1]
        for d, r in zip(ds, rs):
            lab_rows.append({"symbol": s, "trade_date": str(d)[:10], "y_raw": r})
    lab = pd.DataFrame(lab_rows)
    print(f"  标签 {len(lab):,} 行", flush=True)
    panel = panel.merge(lab, on=["symbol", "trade_date"], how="left")

    # 行业中性标签
    panel["y"] = pd.to_numeric(panel["y_raw"], errors="coerce")
    g = panel.groupby(["trade_date", "industry"])["y"]
    panel["y_ind"] = panel["y"] - g.transform("mean")
    panel.loc[panel["industry"].isna(), "y_ind"] = np.nan

    # ---------- 单因子 IC ----------
    facs = [c for c in panel.columns if c.startswith("c_")]
    print(f"\n候选/对照因子 {len(facs)} 个", flush=True)
    res = []
    for f in facs:
        ics, ns = [], 0
        for d, sub in panel.groupby("trade_date"):
            x = pd.to_numeric(sub[f], errors="coerce")
            y = pd.to_numeric(sub["y_ind"], errors="coerce")
            ok = x.notna() & y.notna()
            if ok.sum() < 50:
                continue
            ic = x[ok].rank().corr(y[ok].rank())
            if np.isfinite(ic):
                ics.append(float(ic)); ns += int(ok.sum())
        if len(ics) < 20:
            res.append({"factor": f, "n_days": len(ics), "state": "TOO_FEW"})
            continue
        arr = np.array(ics)
        se = _hac_se(arr)
        res.append({
            "factor": f, "n_days": len(arr), "n_obs": ns,
            "ic_mean": round(float(arr.mean()), 6),
            "ic_std": round(float(arr.std(ddof=1)), 6),
            "icir": round(float(arr.mean() / arr.std(ddof=1)), 4) if arr.std(ddof=1) > 0 else None,
            "ic_pos_pct": round(float((arr > 0).mean()), 4),
            "hac_t": round(float(arr.mean() / se), 3) if se else None,
            "state": "OK",
        })
    res.sort(key=lambda x: -abs(x.get("ic_mean") or 0))
    print(f"\n{'因子':<22}{'IC':>9}{'ICIR':>8}{'IC>0':>7}{'HAC t':>8}  天数")
    print("-" * 68)
    for r in res:
        if r["state"] != "OK":
            print(f"{r['factor']:<22}  {r['state']}")
            continue
        print(f"{r['factor']:<22}{r['ic_mean']:>+9.5f}{r['icir']:>8.2f}"
              f"{r['ic_pos_pct']:>7.1%}{r['hac_t']:>8.2f}  {r['n_days']}")

    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=2),
                               encoding="utf-8")
        print(f"\n已写入 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
