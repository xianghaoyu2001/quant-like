# -*- coding: utf-8 -*-
"""因子**贡献衰减**分析：每个因子的分年 rank-IC，看谁在失效。

## 为什么用 IC 时间序列而不是看模型重要性

模型重要性是**训练期的一个静态快照**，它不告诉你"这个因子的信息是在变强还是变弱"。
衰减必须看**样本外、随时间**的预测力：

    IC(factor, period) = mean over days in period of Spearman(factor_t, forward_ret_t)

把 period 切成半年/一年，就能看出趋势（斜率 / 首尾对比）。

## 标签口径

    20 日前向收益，**行业内去均值**（与训练标签一致）
    → 这样得到的 IC 才是模型真正在学的那个目标上的预测力

## 用法（建议在服务器跑，缓存 2.5GB）

    python scripts/factor_decay.py --profile star --out decay_star.json
    python scripts/factor_decay.py --profile main --top 30
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from aiq.config import load_config  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="star", choices=["star", "main"])
    ap.add_argument("--h", type=int, default=20)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--min-n", type=int, default=200,
                    help="单日截面最少股票数")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cfg = load_config()
    data_dir = Path(cfg["paths"]["data_dir"])
    store = SqliteStore(data_dir / cfg["paths"]["db_file"])

    caches = sorted((data_dir / "cache").glob("features_*.pkl"))
    if not caches:
        print("找不到特征缓存")
        return 2
    d = joblib.load(caches[-1])
    fr = d.get("frame") if isinstance(d, dict) else d
    print(f"缓存 {caches[-1].name}  {fr.shape}", flush=True)

    # 只保留本轨股票（用当前生产模型的 cols 判断轨内）
    from aiq.ml.registry import resolve_model_path
    row = store.query_one(
        "SELECT model_version, path FROM model_registry WHERE kind='lgb' AND regime IS NULL"
        " AND profile=? AND status!='retired' ORDER BY trained_at DESC LIMIT 1", (a.profile,))
    art = joblib.load(resolve_model_path(row["path"], data_dir))
    model_cols = set(art["cols"])
    industry_map: dict[str, str] = art.get("industry_map") or {}
    print(f"模型 {row['model_version']}  特征 {len(model_cols)} 个  行业映射 {len(industry_map)} 只",
          flush=True)

    fr["date"] = fr["date"].astype(str).str.slice(0, 10)
    fr["symbol"] = fr["symbol"].astype(str).str.zfill(6)
    fr = fr.sort_values(["symbol", "date"])

    # 20 日前向收益（按股票分组 shift(-h)）
    close_col = "f_close" if "f_close" in fr.columns else None
    if close_col is None:
        # 缓存里没有收盘价时，直接从库里取
        bars = pd.DataFrame(store.query(
            "SELECT trade_date AS date, symbol, close FROM daily_bar WHERE data_version='v1'"))
        bars["date"] = bars["date"].astype(str).str.slice(0, 10)
        bars["symbol"] = bars["symbol"].astype(str).str.zfill(6)
        fr = fr.merge(bars, on=["date", "symbol"], how="left")
        close_col = "close"
    g = fr.groupby("symbol", sort=False)[close_col]
    fr["fwd"] = g.shift(-a.h) / fr[close_col] - 1.0
    fr = fr[np.isfinite(fr["fwd"])]
    # 行业内去均值（与训练标签同口径）
    if industry_map:
        fr["ind"] = fr["symbol"].map(lambda s: industry_map.get(s) or "__NA__")
        fr["y"] = fr["fwd"] - fr.groupby(["date", "ind"])["fwd"].transform("mean")
    else:
        fr["y"] = fr["fwd"]
    print(f"有效样本 {len(fr):,}  日期 {fr['date'].nunique()}  "
          f"({fr['date'].min()} ~ {fr['date'].max()})", flush=True)

    # 每半年一个区间
    fr["ym"] = fr["date"].str.slice(0, 4) + "H" + np.where(
        fr["date"].str.slice(5, 7).astype(int) <= 6, "1", "2")
    periods = sorted(fr["ym"].unique())

    # 只分析模型实际使用的因子
    factors = [c for c in fr.columns if c.startswith("f_") and c in model_cols]
    print(f"分析 {len(factors)} 个模型内因子，{len(periods)} 个半年度区间", flush=True)

    # 逐日逐因子 rank-IC（向量化：先 rank 再按日期分组求相关）
    out: dict[str, dict[str, float]] = {}
    for f in factors:
        col = pd.to_numeric(fr[f], errors="coerce")
        good = np.isfinite(col) & np.isfinite(fr["y"])
        if good.sum() < 1000:
            continue
        sub = fr.loc[good, ["date", "y"]].copy()
        sub["x"] = col[good].to_numpy()
        # 按日 rank 后求 Pearson = Spearman
        sub["rx"] = sub.groupby("date")["x"].rank()
        sub["ry"] = sub.groupby("date")["y"].rank()
        cnt = sub.groupby("date")["x"].size()
        sub = sub[sub["date"].map(cnt) >= a.min_n]
        if sub.empty:
            continue
        # 逐日 Pearson（向量化：协方差/标准差）
        grp = sub.groupby("date")
        mx = grp["rx"].transform("mean")
        my = grp["ry"].transform("mean")
        sub["dx"] = sub["rx"] - mx
        sub["dy"] = sub["ry"] - my
        agg = sub.groupby("date").apply(
            lambda t: (t["dx"] * t["dy"]).sum()
            / (np.sqrt((t["dx"] ** 2).sum() * (t["dy"] ** 2).sum()) or np.nan),
            include_groups=False)
        ic = agg.dropna()
        if len(ic) < 60:
            continue
        ic.index = ic.index.astype(str)
        # BUGFIX（2026-10-24）：之前用 "2020H1" 去 startswith("2020-04-03") 永远为假
        # → 所有因子区间数=0。改为把日期映射成半年度标签再 groupby。
        lab = pd.Series(
            [d[:4] + ("H1" if int(d[5:7]) <= 6 else "H2") for d in ic.index],
            index=ic.index)
        per = {}
        for p, v in ic.groupby(lab):
            if len(v) >= 20:
                per[str(p)] = float(v.mean())
        out[f] = per
        print(f"  {f:24s} 全期 IC={ic.mean():+.4f}  区间数={len(per)}", flush=True)

    # 汇总与趋势
    rows = []
    for f, per in out.items():
        ps = [p for p in periods if p in per]
        if len(ps) < 3:
            continue
        vals = np.array([per[p] for p in ps], dtype=float)
        x = np.arange(len(vals), dtype=float)
        slope = float(np.polyfit(x, vals, 1)[0]) if len(vals) >= 3 else 0.0
        half = len(vals) // 2
        early = float(vals[:half].mean())
        late = float(vals[half:].mean())
        rows.append({"factor": f, "ic_all": float(vals.mean()),
                     "ic_early": early, "ic_late": late,
                     "delta": late - early, "slope_per_period": slope,
                     "n_periods": len(ps),
                     "series": {p: per[p] for p in ps}})
    df = pd.DataFrame(rows).sort_values("ic_all", ascending=False)

    print(f"\n{'='*96}")
    print(f"{'因子':26s} {'全期IC':>8s} {'前期':>8s} {'后期':>8s} {'Δ':>8s} {'斜率':>9s}  趋势")
    print("=" * 96)
    for r in df.head(a.top).itertuples():
        trend = "衰减" if r.delta < -0.005 else ("增强" if r.delta > 0.005 else "稳定")
        print(f"{r.factor:26s} {r.ic_all:+8.4f} {r.ic_early:+8.4f} {r.ic_late:+8.4f} "
              f"{r.delta:+8.4f} {r.slope_per_period:+9.5f}  {trend}")

    dec = df[df["delta"] < -0.005].sort_values("delta")
    inc = df[df["delta"] > 0.005].sort_values("delta", ascending=False)
    print(f"\n显著衰减（Δ<-0.005）: {len(dec)} 个")
    for r in dec.head(10).itertuples():
        print(f"  {r.factor:26s} Δ={r.delta:+.4f}  ({r.ic_early:+.4f} → {r.ic_late:+.4f})")
    print(f"\n显著增强（Δ>+0.005）: {len(inc)} 个")
    for r in inc.head(10).itertuples():
        print(f"  {r.factor:26s} Δ={r.delta:+.4f}  ({r.ic_early:+.4f} → {r.ic_late:+.4f})")

    if a.out:
        Path(a.out).write_text(json.dumps(
            {"profile": a.profile, "h": a.h, "periods": periods,
             "factors": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n已写 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
