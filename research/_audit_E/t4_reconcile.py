# -*- coding: utf-8 -*-
"""T4 核对：把 lead 的 -2.74% / +0.98% / 0.079 与两条口径对齐。

口径 A（反事实面板，大样本）：prediction 每日全截面 top-K。
口径 B（实际推送）：recommendation 的 buy 流水（≈225 笔），每 (profile,symbol,day) 去重。
口径 C（五分档）：每日按 score 分 5 档，看毛收益与行业中性的档位单调性。
"""
from __future__ import annotations

import sqlite3
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, r"E:\ai-quant")

DB = r"E:\aiq-portable\data\aiq.db"
H = 20
K = {"star": 4, "main": 5}
COST = 2 * 0.00025 + 0.0005 + 2 * 0.001   # 与 train.py:232 同源（双边佣金+印花+双边滑点）


def load():
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    ind = {str(r["symbol"]).zfill(6): (r["industry"] or "?")
           for r in c.execute("SELECT symbol, industry FROM instrument")}
    rows = list(c.execute(
        "SELECT profile, date, symbol, score, ts FROM prediction "
        "WHERE profile IN ('star','main') AND score IS NOT NULL ORDER BY ts"))
    pred: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        pred[r["profile"]][r["date"]][str(r["symbol"]).zfill(6)] = float(r["score"])
    recs = list(c.execute(
        "SELECT profile, ts, symbol, action, ref_price, target_qty FROM recommendation "
        "WHERE action='buy' ORDER BY ts"))
    c.row_factory = None
    bars = list(c.execute(
        "SELECT symbol, trade_date, open, close FROM daily_bar "
        "WHERE data_version='v1' AND trade_date>='2026-05-01' AND trade_date<='2026-10-22'"))
    c.close()
    df = pd.DataFrame(bars, columns=["symbol", "trade_date", "open", "close"])
    bars_by_symbol = {}
    for sym, g in df.groupby("symbol", sort=False):
        bars_by_symbol[str(sym).zfill(6)] = g.sort_values("trade_date").reset_index(drop=True)
    return pred, bars_by_symbol, ind, recs


def fwd_map(bars_by_symbol, h):
    from aiq.ml.labels import forward_returns
    out = {}
    for sym, (dates, ret, _v) in forward_returns(bars_by_symbol, h, cost_rate=0.0).items():
        out[sym] = {str(pd.Timestamp(d))[:10]: float(r) for d, r in zip(dates, ret) if r == r}
    return out


def day_stats(score: dict[str, float], fwd: dict, ind: dict, all_fwd_today: dict,
              k: int) -> dict | None:
    """单日 top-K / 五分档 指标。"""
    pairs = [(s, sc, fwd.get(s, {}).get(d)) for s, sc in score.items()]
    return None


def main() -> int:
    pred, bars, ind, recs = load()
    fwd = fwd_map(bars, H)

    # 每日全市场（两轨合并）中位收益
    dates_all = sorted({d for pf in pred for d in pred[pf]})
    mkt_med: dict[str, float] = {}
    track_med: dict[str, dict[str, float]] = defaultdict(dict)
    ind_med: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)  # date->ind->med
    for d in dates_all:
        vals, per_ind = [], defaultdict(list)
        per_track = defaultdict(list)
        for pf in ("star", "main"):
            for s in pred[pf].get(d, {}):
                v = fwd.get(s, {}).get(d)
                if v is None or v != v:
                    continue
                vals.append(v)
                per_ind[ind.get(s, "?")].append(v)
                per_track[pf].append(v)
        if len(vals) >= 30:
            mkt_med[d] = float(np.median(vals))
        for pf, vs in per_track.items():
            if len(vs) >= 10:
                track_med[pf][d] = float(np.median(vs))
        for i, vs in per_ind.items():
            if len(vs) >= 3:
                ind_med[d][i] = float(np.median(vs))

    print(f"dates={len(dates_all)}  有全市场中位的日期={len(mkt_med)}")

    print("\n" + "=" * 78)
    print("口径 A：prediction 每日 top-K（大样本反事实）")
    print("=" * 78)
    for pf in ("star", "main"):
        rows = []
        for d in sorted(mkt_med):
            score = pred[pf].get(d) or {}
            items = [(s, sc) for s, sc in score.items()
                     if (v := fwd.get(s, {}).get(d)) is not None and v == v]
            if len(items) < 30:
                continue
            items.sort(key=lambda kv: -kv[1])
            k = K[pf]
            sel = items[:k]
            ret = np.mean([fwd[s][d] for s, _ in sel])
            neut = np.mean([fwd[s][d] - ind_med[d].get(ind.get(s, "?"), np.nan)
                            for s, _ in sel
                            if not np.isnan(ind_med[d].get(ind.get(s, "?"), np.nan))])
            rows.append({
                "d": d, "k": len(sel),
                "gross": ret - mkt_med[d],
                "track": ret - track_med[pf].get(d, np.nan),
                "neut": neut,
                "net": ret - mkt_med[d] - COST,
                "indbeta": np.mean([ind_med[d].get(ind.get(s, "?"), np.nan)
                                    for s, _ in sel]) - mkt_med[d],
            })
        df = pd.DataFrame(rows).dropna(subset=["gross"])
        print(f"\n  [{pf}] n_days={len(df)}")
        for col, label in (("gross", "毛 alpha vs 全市场中位"),
                           ("net", "净 alpha（扣 0.5% 成本）"),
                           ("track", "vs 同轨中位"),
                           ("neut", "行业内中性（ret-行业中位）"),
                           ("indbeta", "所选行业 beta vs 全市场")):
            x = df[col].dropna()
            t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan
            print(f"    {label:26s} mean={x.mean():+.2%} t={t:+.2f} "
                  f"win={(x > 0).mean():.0%} n={len(x)}")

    print("\n" + "=" * 78)
    print("口径 C：五分档单调性（每日按 score 分 5 档，'5档'=最高分）")
    print("=" * 78)
    for pf in ("star", "main"):
        q_gross = defaultdict(list)
        q_neut = defaultdict(list)
        mono = []
        for d in sorted(mkt_med):
            score = pred[pf].get(d) or {}
            items = [(s, sc) for s, sc in score.items()
                     if (v := fwd.get(s, {}).get(d)) is not None and v == v]
            if len(items) < 50:
                continue
            items.sort(key=lambda kv: -kv[1])
            n = len(items)
            bucket_mean = []
            for q in range(5):
                lo, hi = int(n * q / 5), int(n * (q + 1) / 5)
                part = items[lo:hi]
                if not part:
                    bucket_mean.append(np.nan)
                    continue
                g = np.mean([fwd[s][d] for s, _ in part])
                nn = [fwd[s][d] - ind_med[d].get(ind.get(s, "?"), np.nan)
                      for s, _ in part]
                nn = [v for v in nn if v == v]
                q_gross[q].append(g)
                if nn:
                    q_neut[q].append(float(np.mean(nn)))
                bucket_mean.append(g)
            if all(v == v for v in bucket_mean):
                # 单调性 = 档位序 与 收益序 的 Spearman
                from scipy.stats import spearmanr
                rho, _ = spearmanr(range(5), bucket_mean)
                mono.append(rho)
        print(f"\n  [{pf}]")
        for q in range(5):
            g = np.array(q_gross[q])
            nn = np.array(q_neut[q])
            print(f"    Q{q+1}: 毛收益 mean={g.mean():+.2%} n={len(g):3d}   "
                  f"行业中性 mean={nn.mean() if len(nn) else float('nan'):+.2%}")
        spread = np.array(q_gross[4]) - np.array(q_gross[0])
        print(f"    Q5-Q1 毛价差 mean={spread.mean():+.2%} "
              f"t={spread.mean()/(spread.std(ddof=1)/np.sqrt(len(spread))):+.2f}")
        print(f"    档位单调性 Spearman mean={np.mean(mono):+.3f} n_days={len(mono)}")

    print("\n" + "=" * 78)
    print("口径 B：实际推送 recommendation 的 buy（去重后）")
    print("=" * 78)
    seen = set()
    per_track = defaultdict(list)
    for r in recs:
        d = str(r["ts"])[:10]
        s = str(r["symbol"]).zfill(6)
        key = (r["profile"], d, s)
        if key in seen:
            continue
        seen.add(key)
        v = fwd.get(s, {}).get(d)
        if v is None or v != v:
            continue
        per_track[r["profile"]].append((d, s, v))
    for pf, rows in per_track.items():
        df = pd.DataFrame(rows, columns=["d", "s", "ret"])
        df["mkt"] = df["d"].map(mkt_med)
        df["trk"] = df["d"].map(track_med[pf])
        df["ind"] = df["s"].map(lambda s: ind.get(s, "?"))
        df = df.dropna(subset=["mkt"])
        df["gross"] = df["ret"] - df["mkt"]
        df["track"] = df["ret"] - df["trk"]
        df["net"] = df["gross"] - COST
        df["neut"] = df.apply(
            lambda r: r["ret"] - ind_med[r["d"]].get(r["ind"], np.nan), axis=1)
        print(f"\n  [{pf}] n_trades={len(df)}")
        for col, label in (("ret", "原始收益"), ("gross", "毛 alpha vs 全市场中位"),
                           ("net", "净 alpha"), ("track", "vs 同轨中位"),
                           ("neut", "行业内中性")):
            x = df[col].dropna()
            t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan
            print(f"    {label:24s} mean={x.mean():+.2%} t={t:+.2f} "
                  f"win={(x > 0).mean():.0%} n={len(x)}")
        print(f"    行业分布 top6: {df['ind'].value_counts().head(6).to_dict()}")
        # 同日同行业重复（组合集中度代理）
        dup = df.groupby(["d", "ind"]).size()
        print(f"    同(日,行业)买入次数>1 的比例: "
              f"{(dup > 1).sum()}/{len(dup)} = {(dup > 1).mean():.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
