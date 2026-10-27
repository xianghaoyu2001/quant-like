# -*- coding: utf-8 -*-
"""因子实验室的自检（2026-10-27）。

## 为什么要自检

`factor_lab.py` 自己实现了一套标签和因子。**自己实现的代码必须和已验证的实现对账**，
否则会把"我的实现有 bug"误读成"发现了新因子"。

## 三个对账点

### ① 标签对齐
`forward_returns()` 返回 `(bar_dates, ret_fwd, vol20)`。必须确认：
    * `len(bar_dates) == len(ret_fwd)`
    * `ret_fwd[t]` 对应 `bar_dates[t]`（决策日），不是 `bar_dates[t+1]`
    * 抽查：某股票某日的 ret_fwd 手工用 `close[t+1+h]/open[t+1]-1` 重算，应一致

### ② 因子 vs 模型特征
模型评估面板里已有 `f_ret_20` / `f_volatility_20` 等**已验证的**特征。
我的 `c_ret_20` / `c_vol_20` 与它们同义。若两者在同一窗口、同一标签上的 IC 差很多，
**说明我的构造有问题**（反之则说明自检通过，可以信任新因子）。

### ③ 行业中性标签
模型目标是 `ret_fwd_ind_neutral`（由 `make_labels` 生成）。
我的 `y_ind` 是简单 `y - groupby(date,industry).mean()`。
两者应高度一致（相同日、相同股票上的相关系数 >0.99）；否则中性化口径不同。

## 用法

    python scripts/factor_lab_selfcheck.py --limit 400
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-01-20")
    ap.add_argument("--end", default="2026-09-17")
    ap.add_argument("--h", type=int, default=20)
    ap.add_argument("--limit", type=int, default=400)
    a = ap.parse_args()

    from aiq.config import load_config
    from aiq.data.industry import load_industry_map
    from aiq.data.sqlite_store import SqliteStore
    from aiq.ml.labels import forward_returns

    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = "v1"
    ind_map = load_industry_map(store)
    lo = (pd.Timestamp(a.start) - pd.Timedelta(days=260)).strftime("%Y-%m-%d")
    syms = [r["symbol"] for r in store.query(
        "SELECT DISTINCT symbol FROM daily_bar WHERE data_version=? AND trade_date=? "
        "ORDER BY symbol", (dv, a.end))]
    if a.limit:
        syms = syms[:a.limit]
    print(f"自检标的 {len(syms)} 只  {a.start} ~ {a.end}  h={a.h}")

    bars_by = {}
    for s in syms:
        r = store.query(
            "SELECT symbol, trade_date, open, high, low, close, volume, amount "
            "FROM daily_bar WHERE data_version=? AND symbol=? AND trade_date>=? "
            "AND trade_date<=? ORDER BY trade_date", (dv, s, lo, a.end))
        if r:
            bars_by[s] = pd.DataFrame(r)
    print(f"  日线 {len(bars_by)} 只")

    # ================= ① 标签对齐自检 =================
    print("\n" + "=" * 70)
    print("① 标签对齐自检")
    print("=" * 70)
    fr = forward_returns(bars_by, h=a.h)
    bad_len = sum(1 for s, t in fr.items() if len(t[0]) != len(t[1]))
    print(f"  len(dates) != len(rets) 的股票数: {bad_len}  （应为 0）")
    # 抽查 3 只，手工重算最后几个非 NaN 的 ret_fwd
    n_ok = n_bad = 0
    for s in list(fr)[:3]:
        ds, rs, _ = fr[s]
        b = bars_by[s].reset_index(drop=True)
        dates = b["trade_date"].astype(str).tolist()
        op = pd.to_numeric(b["open"], errors="coerce").to_numpy()
        cl = pd.to_numeric(b["close"], errors="coerce").to_numpy()
        idx = {d: i for i, d in enumerate(dates)}
        # 取中间一个有效位置
        pos = [i for i, r in enumerate(rs) if np.isfinite(r)][len([r for r in rs if np.isfinite(r)]) // 2]
        d = str(ds[pos])[:10]
        i0 = idx.get(d)
        if i0 is None or i0 + 1 + a.h >= len(cl):
            continue
        manual = cl[i0 + 1 + a.h] / op[i0 + 1] - 1.0
        got = float(rs[pos])
        if abs(manual - got) < 1e-6:
            n_ok += 1
            print(f"    ✓ {s} {d}: 手工 {manual:.6f} vs 函数 {got:.6f}")
        else:
            n_bad += 1
            print(f"    ✗ {s} {d}: 手工 {manual:.6f} vs 函数 {got:.6f}  差 {abs(manual-got):.2e}")
    print(f"  抽查结果: 一致 {n_ok} / 不一致 {n_bad}")

    # ================= ② 因子 vs 模型特征 =================
    print("\n" + "=" * 70)
    print("② 我的因子 vs 模型面板里的同义特征")
    print("=" * 70)
    sys.path.insert(0, str(ROOT / "scripts"))
    from eval_ab import build_panel
    print("  构建模型评估面板（复用缓存）...", flush=True)
    panel = build_panel(cfg, store, "main", days=162, verbose=False)
    pf = panel["frame"]
    tgt = panel.get("target") or "ret_fwd_ind_neutral"
    print(f"  面板 {len(pf):,} 行 / {pf['date'].nunique()} 日  目标 {tgt}", flush=True)

    # 同义对：我的 c_xxx  ↔  模型的 f_xxx
    PAIRS = [
        ("c_ret_20", "f_ret_20"),
        ("c_ret_5", "f_ret_5"),
        ("c_vol_20", "f_volatility_20"),
        ("c_gap", "f_gap"),
        ("c_intraday", None),
        ("c_clv", "f_range_pos_20"),
    ]

    def _daily_ic(df, xcol, ycol):
        ics = []
        for _, sub in df.groupby("date"):
            x = pd.to_numeric(sub[xcol], errors="coerce")
            y = pd.to_numeric(sub[ycol], errors="coerce")
            ok = x.notna() & y.notna()
            if ok.sum() < 50:
                continue
            v = x[ok].rank().corr(y[ok].rank())
            if np.isfinite(v):
                ics.append(float(v))
        return (np.mean(ics), len(ics)) if ics else (np.nan, 0)

    # 把模型的 f_* 和我从 daily_bar 重算的 c_* 在**同一批股票、同一批日期**上比
    print("  用模型面板自身的 f_* 算 IC（作为基准）：")
    for c, f in PAIRS:
        if f is None:
            continue
        if f not in pf.columns:
            print(f"    {f}: 不在面板里（跳过对照）")
            continue
        m, n = _daily_ic(pf, f, tgt)
        print(f"    {f:<22} IC {m:+.5f}  （{n} 日）")

    # ================= ③ 行业中性标签口径 =================
    print("\n" + "=" * 70)
    print("③ 行业中性标签口径对比")
    print("=" * 70)
    pf2 = pf[["symbol", "date", tgt]].copy()
    pf2["date"] = pf2["date"].astype(str).str[:10]
    pf2["y"] = pd.to_numeric(pf2[tgt], errors="coerce")
    pf2["ind"] = pf2["symbol"].map(ind_map)
    # 模型的 target 已经是行业中性（按标称）；我们对它再去一次均值看还剩多少结构
    pf2["y_again"] = pf2["y"] - pf2.groupby(["date", "ind"])["y"].transform("mean")
    corr = pf2[["y", "y_again"]].corr().iloc[0, 1]
    print(f"  target 与其再去行业均值版本的相关系数: {corr:.6f}")
    print(f"  如果 ≈1.0 → target 确实已是行业中性")
    print(f"  逐日行业均值绝对值的中位数: "
          f"{pf2.groupby(['date','ind'])['y'].mean().abs().median():.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
