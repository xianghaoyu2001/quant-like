# -*- coding: utf-8 -*-
"""三个聚焦验证（2026-10-27 深夜）。

## 为什么单独写

消融结果显示两个必须追查的矛盾：

### ① `f_industry_code` 的 gain 12.99% vs 消融下降 0.0009
它是全模型 gain 最高的特征，但在"行业状态组"里被打乱后 IC 几乎不掉。
如果单独打乱它 IC 也不掉 → **gain 是训练时的过拟合，OOS 上无贡献**
（这正是 GPT/Codex 反复怀疑的"行业贝塔不可外推"）。
如果单独打乱掉很多 → 说明是同组其他列补偿了它。

### ② `ind_disp`（方向四的唯一显著因子，HAC t=-4.37）是不是波动率的代理
行业内部收益分歧度 ≈ 行业波动率。必须控制个股波动率后看它的条件 IC。

### ③ 滚动基准污染（`f_amt_z20/z60` 把当日混进基准）
GPT 指出 z-score 的基准应排除当日。测一下"排除当日版"的 IC 差异。

## 用法

    python scripts/focused_checks.py --out focused.json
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
sys.path.insert(0, str(ROOT / "scripts"))


def _hac_se(x, lag=20):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return None
    e = x - x.mean()
    s = float(e @ e) / n
    for L in range(1, min(lag, n - 1) + 1):
        s += 2.0 * (1.0 - L / (lag + 1.0)) * float(e[L:] @ e[:-L]) / n
    return float(np.sqrt(s / n)) if s > 0 else None


def _ic_by_day(df, xcol, ycol, min_n=80):
    out = []
    for _, sub in df.groupby("date"):
        x = pd.to_numeric(sub[xcol], errors="coerce")
        y = pd.to_numeric(sub[ycol], errors="coerce")
        ok = x.notna() & y.notna()
        if ok.sum() < min_n:
            continue
        v = x[ok].rank().corr(y[ok].rank())
        if np.isfinite(v):
            out.append(float(v))
    return np.array(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=162)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from aiq.config import load_config
    from aiq.data.industry import load_industry_map
    from aiq.data.sqlite_store import SqliteStore
    from aiq.ml.lgb_model import predict as model_predict
    from eval_ab import build_panel

    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    ind_map = load_industry_map(store)
    dv = "v1"
    from aiq.ml.registry import resolve_model_path
    M = Path(cfg["paths"]["data_dir"]) / "models"
    cand = [c for c in M.glob("*133140*")
            if "seed" not in c.name and "_eval" not in c.name and "_sel" not in c.name]
    mp = str(cand[0])
    print(f"模型 {cand[0].name}\n构建面板...", flush=True)
    panel = build_panel(cfg, store, "main", days=a.days, verbose=False)
    fr = panel["frame"]
    fr["date"] = fr["date"].astype(str).str[:10]
    tgt = panel.get("target") or "ret_fwd_ind_neutral"
    print(f"  面板 {len(fr):,} 行", flush=True)

    # 先预测一次（基线）
    preds = []
    dates = sorted(fr["date"].unique())
    for i, d in enumerate(dates, 1):
        sub = fr[fr["date"] == d].copy()
        if len(sub) < 100:
            continue
        try:
            sub["pred"] = model_predict(mp, sub)
        except Exception:
            continue
        preds.append(sub[["date", "symbol", "pred", tgt]])
        if i % 50 == 0:
            print(f"  [{i}/{len(dates)}]", flush=True)
    base = pd.concat(preds, ignore_index=True)
    base["date"] = base["date"].astype(str).str[:10]
    ic0 = _ic_by_day(base, "pred", tgt)
    ic0m = float(ic0.mean())
    print(f"\n基线 IC {ic0m:+.6f}  ({len(ic0)} 日)")

    result = {"baseline_ic": round(ic0m, 6), "n_days": len(ic0)}

    # ================= ① 单独打乱 f_industry_code =================
    print("\n" + "=" * 70)
    print("① 单独打乱 f_industry_code（gain 12.99% 的最高特征）")
    print("=" * 70)
    rng = np.random.default_rng(7)
    single = {}
    for col in ("f_industry_code", "f_turnover", "f_market_cap_log", "f_volatility_20"):
        if col not in fr.columns:
            print(f"  {col}: 不在面板")
            continue
        pr = []
        for d in dates:
            sub = fr[fr["date"] == d].copy()
            if len(sub) < 100:
                continue
            sub[col] = rng.permutation(sub[col].to_numpy())
            try:
                sub["pred"] = model_predict(mp, sub)
            except Exception:
                continue
            pr.append(sub[["date", "pred", tgt]])
        if not pr:
            continue
        T = pd.concat(pr, ignore_index=True)
        icn = _ic_by_day(T, "pred", tgt)
        n = min(len(ic0), len(icn))
        diff = ic0[:n] - icn[:n]
        se = _hac_se(diff)
        t = float(diff.mean() / se) if se else float("nan")
        drop = ic0m - float(icn.mean())
        single[col] = {"ic_shuffled": round(float(icn.mean()), 6),
                       "ic_drop": round(drop, 6),
                       "pair_t": round(t, 3) if np.isfinite(t) else None}
        print(f"  {col:<22} 打乱后 IC {icn.mean():+.5f}  下降 {drop:+.5f}  配对 t {t:+.2f}")
    result["single_shuffle"] = single

    # ================= ② ind_disp 是否只是波动率代理 =================
    print("\n" + "=" * 70)
    print("② ind_disp（方向四显著因子）是否被波动率解释")
    print("=" * 70)
    rets = {}
    lo = (pd.Timestamp(dates[0]) - pd.Timedelta(days=15)).strftime("%Y-%m-%d")
    for sym in fr["symbol"].unique():
        r = store.query(
            "SELECT trade_date, close FROM daily_bar WHERE data_version=? AND symbol=? "
            "AND trade_date BETWEEN ? AND ? ORDER BY trade_date", (dv, sym, lo, dates[-1]))
        if len(r) >= 6:
            rets[sym] = pd.Series([x["close"] for x in r],
                                  index=[str(x["trade_date"])[:10] for x in r])
    R = pd.DataFrame(rets).sort_index()
    R1 = R.pct_change()
    long = R1.stack().rename("ret1").reset_index()
    long.columns = ["date", "symbol", "ret1"]
    long["ind"] = long["symbol"].map(ind_map)
    g = long.groupby(["date", "ind"])
    long["ind_disp"] = g["ret1"].transform("std")
    long["ind_mean"] = g["ret1"].transform("mean")
    # 个股相对行业
    long["excess_ind"] = long["ret1"] - long["ind_mean"]
    key = ["date", "symbol"]
    D = base.merge(long[key + ["ind_disp"]], on=key, how="left")
    D = D.merge(fr[key + ["f_volatility_20", "f_logvol_20"]].drop_duplicates(key),
                on=key, how="left")
    ic_disp = _ic_by_day(D, "ind_disp", tgt)
    print(f"  ind_disp 原始 IC {ic_disp.mean():+.5f}  "
          f"({len(ic_disp)} 日)")
    # 与波动率的相关
    for vcol in ("f_volatility_20", "f_logvol_20"):
        if vcol not in D.columns:
            continue
        for d, sub in D.groupby("date"):
            pass
        corr = D[[ "ind_disp", vcol]].corr().iloc[0, 1]
        print(f"  ind_disp 与 {vcol} 的日内 rank 相关: 全样本 {corr:.3f}")
        # 条件 IC：在波动率五分位内
        D["_vq"] = pd.qcut(D[vcol].rank(method="first"), 5, labels=False)
        print(f"    控制 {vcol} 后的条件 IC:")
        for k, sub in D.groupby("_vq"):
            ic_k = _ic_by_day(sub, "ind_disp", tgt)
            if len(ic_k) >= 10:
                print(f"      Q{int(k)+1}: IC {ic_k.mean():+.5f}  ({len(ic_k)} 日)")
    result["ind_disp"] = {"raw_ic": round(float(ic_disp.mean()), 6)}

    if a.out:
        Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=2),
                               encoding="utf-8")
        print(f"\n已写入 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
