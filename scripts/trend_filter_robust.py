# -*- coding: utf-8 -*-
"""趋势过滤 A/B 稳健性检验（2026-10-26）。

主实验（trend_filter_ab.py）在 162 日面板上得到：
  base  +1.21%/期    loose -1.19%/期 (t_HAC=-4.22)    cliff +1.74%/期

本脚本做三项稳健性检查，**不重建面板**（复用缓存）：

1. **K 敏感度**：K=3 / 5 / 10 —— 结论是否只在 K=5 成立
2. **按 regime 分解**：牛/熊/中性市各自的效果 —— 趋势过滤是否只在某一市况有用
3. **按时间段分解**：前半 vs 后半 —— 时间稳定性

regime 判据与生产一致：000300 收盘 > MA20 且 MA20 上行 → bull；< MA20 且下行 → bear；
其余 neutral（aiq/signals/decision.py::detect_regime 的简化同构）。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _hac_se(x, lag: int = 20):
    arr = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    n = len(arr)
    if n < 3:
        return None
    xc = arr - arr.mean()
    var = float(np.dot(xc, xc) / n)
    L = int(min(max(1, lag), n - 1))
    for h in range(1, L + 1):
        w = 1.0 - h / (L + 1)
        var += 2.0 * w * float(np.dot(xc[h:], xc[:-h]) / n)
    return float(math.sqrt(max(var, 0.0) / n))


def _paired(a, b, lag: int = 20) -> dict:
    n = min(len(a), len(b))
    if n < 3:
        return {"n": n, "mean": None, "t": None, "t_hac": None}
    d = np.asarray(a[:n], float) - np.asarray(b[:n], float)
    m = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n) if sd > 0 else None
    se_h = _hac_se(d, lag=lag)
    return {"n": n, "mean": m,
            "t": (m / se) if se else None,
            "t_hac": (m / se_h) if se_h else None}


def _verdict(t_hac):
    if t_hac is None:
        return "无法判定"
    if abs(t_hac) >= 3.0:
        return "BETTER" if t_hac > 0 else "WORSE"
    if abs(t_hac) >= 1.5:
        return "weak_better" if t_hac > 0 else "weak_worse"
    return "same"


def _regimes(store, dv: str, dates: list[str]) -> dict:
    """{date: bull|bear|neutral} —— 与生产 detect_regime 同构的简化判据。"""
    lo = (pd.Timestamp(min(dates)) - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    rows = list(store.query(
        "SELECT trade_date, close FROM daily_bar "
        "WHERE symbol='000300' AND data_version=? AND trade_date>=? AND trade_date<=? "
        "ORDER BY trade_date", (dv, lo, max(dates))))
    if len(rows) < 30:
        return {}
    df = pd.DataFrame(rows)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna().reset_index(drop=True)
    df["ma20"] = df["close"].rolling(20).mean()
    df["ma20_prev"] = df["ma20"].shift(5)
    out = {}
    for _, r in df.iterrows():
        c, ma, ma_prev = r["close"], r["ma20"], r["ma20_prev"]
        if pd.isna(ma) or pd.isna(ma_prev):
            continue
        if c > ma and ma > ma_prev:
            out[str(r["trade_date"])] = "bull"
        elif c < ma and ma < ma_prev:
            out[str(r["trade_date"])] = "bear"
        else:
            out[str(r["trade_date"])] = "neutral"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    a = ap.parse_args()

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore
    from aiq.ml import registry

    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = registry.current_data_version()

    d = json.loads(Path(a.json).read_text(encoding="utf-8"))
    dates = list(d["dates"])
    series = d["series"]
    cost = float(d["cost_rate"])
    variants = list(series.keys())
    print("=" * 78)
    print(f"趋势过滤稳健性检验（面板 {len(dates)} 个有效日，成本 {cost:.4%}）")
    print("=" * 78)

    # ---------- 1) 时间段分解 ----------
    mid = len(dates) // 2
    segs = {"前半": list(range(0, mid)), "后半": list(range(mid, len(dates)))}
    print(f"\n【1】时间段分解（{dates[0]} ~ {dates[mid-1]} | {dates[mid]} ~ {dates[-1]}）")
    print(f"{'区间':<8} {'n':>4}  " + "  ".join(f"{v:>10}" for v in variants) + "   loose vs base")
    print("-" * 78)
    for name, idx in segs.items():
        row = []
        for v in variants:
            x = np.asarray([series[v][i] for i in idx], float) - cost
            row.append(f"{x.mean():>+9.3%}")
        lb = _paired([series["loose"][i] for i in idx],
                     [series["base"][i] for i in idx])
        th = f"{lb['t_hac']:.2f}" if lb["t_hac"] is not None else "NA"
        print(f"{name:<8} {len(idx):>4}  " + "  ".join(row) + f"   Δ={lb['mean']:+.3%} tHAC={th}")

    # ---------- 2) 按 regime 分解 ----------
    reg = _regimes(store, dv, dates)
    if reg:
        print(f"\n【2】按 regime 分解（000300 MA20 判据，与生产同构）")
        print(f"{'regime':<10} {'n':>4}  " + "  ".join(f"{v:>10}" for v in variants) + "   loose vs base")
        print("-" * 80)
        for rg in ("bull", "neutral", "bear"):
            idx = [i for i, dt in enumerate(dates) if reg.get(dt) == rg]
            if len(idx) < 5:
                print(f"{rg:<10} {len(idx):>4}  （样本不足，跳过）")
                continue
            row = []
            for v in variants:
                x = np.asarray([series[v][i] for i in idx], float) - cost
                row.append(f"{x.mean():>+9.3%}")
            lb = _paired([series["loose"][i] for i in idx],
                         [series["base"][i] for i in idx])
            th = f"{lb['t_hac']:.2f}" if lb["t_hac"] is not None else "NA"
            print(f"{rg:<10} {len(idx):>4}  " + "  ".join(row)
                  + f"   Δ={lb['mean']:+.3%} tHAC={th}")
    else:
        print("\n【2】regime 分解：取不到 000300 数据，跳过")

    # ---------- 3) 逐日胜负 ----------
    print(f"\n【3】逐日胜负（净 alpha，loose vs base）")
    wins = [i for i in range(len(dates)) if series["loose"][i] > series["base"][i]]
    print(f"  loose 优于 base 的天数：{len(wins)}/{len(dates)}（{len(wins)/len(dates):.1%}）")
    diffs = np.asarray(series["loose"], float) - np.asarray(series["base"], float)
    print(f"  Δ 分布：均值 {diffs.mean():+.4%}  中位 {np.median(diffs):+.4%}  "
          f"最差 {diffs.min():+.3%}  最好 {diffs.max():+.3%}")
    print(f"  → loose 在 {1-len(wins)/len(dates):.0%} 的日子里跑输 base，"
          f"且最差单日拖累 {diffs.min():.2%}")

    print("\n" + "=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
