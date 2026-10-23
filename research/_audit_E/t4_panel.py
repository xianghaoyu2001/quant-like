# -*- coding: utf-8 -*-
"""T4 反事实面板：行业约束对分轨 top-K 毛收益 alpha 的影响（只读生产库）。

口径（与 aiq.ml.eval_holdout / 标签 forward_returns 对齐）：
- 决策日 T 的分数 = prediction 表当日最后一个 cycle 的 score（同股多 cycle 取 ts 最大）
- 前向收益 ret = close_{T+1+h} / open_{T+1} - 1 - 0（h=ml.label_h=20），
  直接用 aiq.ml.labels.forward_returns（含 |gap|>21% 与 |ret|>100% 清洗）
- alpha（毛口径） = 当日 top-K 均值收益 − 当日**全截面中位数**收益（两轨合并=全市场）
- alpha（轨内中位口径） = 当日 top-K 均值 − 当日**同轨中位数**
- alpha（行业中位口径） = 当日 top-K 均值 − 当日**所选行业的中位数加权**（行业内中性）
- 组合方案：
    base     : 纯分数 top-K（现状 combine 语义）
    c2/c1    : 行业计数上限 2 / 1，按分数降序补位（= 我们新增的"行业感知选股"）
    w25      : 行业权重上限 max_industry_frac=0.25（等权 position_frac 估算）
    mom      : 剔除 20 日行业内中位动量 < 全市场中位 的行业（行业贝塔中性）
    c2+mom   : 二者叠加
"""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import sqlite3

sys.path.insert(0, r"E:\ai-quant")

DB = r"E:\aiq-portable\data\aiq.db"
H = 20            # label_h
K = {"star": 4, "main": 5}
POS = {"star": 0.25, "main": 0.12}   # position_frac（估算行业权重用）


def load_data():
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    ind = {str(r["symbol"]).zfill(6): (r["industry"] or "?")
           for r in c.execute("SELECT symbol, industry FROM instrument")}
    # 预测：每 (profile,date,symbol) 取最后一个 cycle
    rows = list(c.execute(
        "SELECT profile, date, symbol, score, ts FROM prediction "
        "WHERE profile IN ('star','main') AND score IS NOT NULL "
        "ORDER BY ts"))
    pred: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        pred[r["profile"]][r["date"]][str(r["symbol"]).zfill(6)] = float(r["score"])
    # 日线窗口（仅需要的列 + 区间）；用 tuple 行，避免 sqlite3.Row 被 pandas 当标量
    lo, hi = "2026-05-01", "2026-10-22"
    c.row_factory = None
    bars = list(c.execute(
        "SELECT symbol, trade_date, open, close FROM daily_bar "
        "WHERE data_version='v1' AND trade_date>=? AND trade_date<=?", (lo, hi)))
    c.close()
    df = pd.DataFrame(bars, columns=["symbol", "trade_date", "open", "close"])
    print(f"bars rows={len(df)} symbols={df['symbol'].nunique()}")
    bars_by_symbol = {}
    for sym, g in df.groupby("symbol", sort=False):
        g = g.sort_values("trade_date")
        bars_by_symbol[str(sym).zfill(6)] = g.reset_index(drop=True)
    return pred, bars_by_symbol, ind


def fwd_returns(bars_by_symbol, h: int):
    from aiq.ml.labels import forward_returns
    out = {}
    for sym, (dates, ret, _vol) in forward_returns(bars_by_symbol, h, cost_rate=0.0).items():
        out[sym] = {str(pd.Timestamp(d))[:10]: float(r) for d, r in zip(dates, ret)
                    if r == r}
    return out


def select(score: dict[str, float], k: int, ind: dict[str, str], *,
           ind_cap: int | None = None, w_cap: float | None = None,
           pos: float = 0.1, mom_ok: set[str] | None = None) -> list[str]:
    """行业感知的 top-K 选择（与实现同语义，用于反事实）。"""
    order = sorted(score.items(), key=lambda kv: -kv[1])
    picked: list[str] = []
    cnt: dict[str, int] = defaultdict(int)
    wsum: dict[str, float] = defaultdict(float)
    for sym, _s in order:
        if len(picked) >= k:
            break
        i = ind.get(sym, "?")
        if mom_ok is not None and i not in mom_ok:
            continue
        if ind_cap is not None and cnt[i] >= ind_cap:
            continue
        if w_cap is not None and wsum[i] + pos > w_cap + 1e-9:
            continue
        picked.append(sym)
        cnt[i] += 1
        wsum[i] += pos
    return picked


def industry_momentum(bars_by_symbol, ind, dates: list[str], lookback: int = 20):
    """每个决策日的行业 20 日动量（行业内中位 f_ret_20 近似：用收盘序列算）。

    返回 {date: {industry: mom}}；mom = 行业内个股 20 日收益的中位数。
    """
    ret20: dict[str, dict[str, float]] = {}
    for sym, b in bars_by_symbol.items():
        if b is None or len(b) < lookback + 1:
            continue
        d = b["trade_date"].astype(str).to_numpy()
        cl = b["close"].astype(float).to_numpy()
        m = {}
        for i in range(lookback, len(cl)):
            if cl[i - lookback] > 0:
                m[d[i][:10]] = float(cl[i] / cl[i - lookback] - 1.0)
        ret20[sym] = m
    out: dict[str, dict[str, float]] = {}
    for d in dates:
        per_ind: dict[str, list[float]] = defaultdict(list)
        for sym, m in ret20.items():
            v = m.get(d)
            if v is not None and v == v:
                per_ind[ind.get(sym, "?")].append(v)
        out[d] = {k: float(np.median(v)) for k, v in per_ind.items() if len(v) >= 3}
    return out


def daily_stats(sels: dict[str, list[str]], pred, fwd, ind, profile: str, dates):
    """逐日 alpha（三种口径）。"""
    out = {"gross_mkt": [], "track_med": [], "ind_neutral": [], "chosen_ind_med": [],
           "chosen_ind_beta": []}
    for d in dates:
        score = pred[profile][d]
        picked = sels.get(d) or []
        rets = {s: fwd.get(s, {}).get(d) for s in picked}
        rets = {s: v for s, v in rets.items() if v is not None and v == v}
        if len(rets) < 1:
            continue
        top = float(np.mean(list(rets.values())))
        # 全市场截面（两轨合并）
        allr = []
        for pf in ("star", "main"):
            for s in pred[pf][d]:
                v = fwd.get(s, {}).get(d)
                if v is not None and v == v:
                    allr.append(v)
        if len(allr) < 30:
            continue
        mkt = float(np.median(allr))
        # 同轨截面
        tr = [fwd[s][d] for s in pred[profile][d]
              if s in fwd and d in fwd[s] and fwd[s][d] == fwd[s][d]]
        trk = float(np.median(tr)) if len(tr) >= 10 else np.nan
        # 所选行业的行业内中性：ret - 该股行业当日中位数
        neut = []
        ind_med_of_chosen = []
        for s, v in rets.items():
            i = ind.get(s, "?")
            peers = [fwd[x][d] for x in pred[profile][d]
                     if ind.get(x, "?") == i and x in fwd and d in fwd[x]
                     and fwd[x][d] == fwd[x][d]]
            if len(peers) >= 3:
                im = float(np.median(peers))
                neut.append(v - im)
                ind_med_of_chosen.append(im)
        out["gross_mkt"].append(top - mkt)
        if trk == trk:
            out["track_med"].append(top - trk)
        if neut:
            # 行业中性 alpha 用"top-K 相对自身行业中位"的均值（与 lead 口径一致）
            out["ind_neutral"].append(float(np.mean(neut)))
        if ind_med_of_chosen:
            out["chosen_ind_med"].append(float(np.mean(ind_med_of_chosen)))
            out["chosen_ind_beta"].append(float(np.mean(ind_med_of_chosen)) - mkt)
    return out


def summarize(x: list[float]) -> dict:
    a = np.array([v for v in x if v == v], dtype=float)
    if len(a) < 2:
        return {"n": int(len(a)), "mean": None}
    return {"n": int(len(a)), "mean": float(a.mean()),
            "t": float(a.mean() / (a.std(ddof=1) / np.sqrt(len(a)))),
            "win": float((a > 0).mean())}


def main() -> int:
    pred, bars, ind = load_data()
    fwd = fwd_returns(bars, H)
    print(f"fwd symbols={len(fwd)}")

    for profile in ("star", "main"):
        dates = sorted(pred[profile].keys())
        # 只保留有完整前向收益的日期（至少 30 只有 ret）
        usable = [d for d in dates
                  if sum(1 for s in pred[profile][d]
                         if d in fwd.get(s, {})) >= 30]
        print(f"\n===== {profile}: {len(dates)} dates, usable={len(usable)} "
              f"[{usable[0]}..{usable[-1]}]" if usable else f"{profile}: no usable")
        if not usable:
            continue
        # 行业动量（用于 mom 方案）
        ind_mom = industry_momentum(bars, ind, usable)
        base, c2, c1, w25, mom, c2mom = {}, {}, {}, {}, {}, {}
        for d in usable:
            score = pred[profile][d]
            k = K[profile]
            base[d] = select(score, k, ind)
            c2[d] = select(score, k, ind, ind_cap=2)
            c1[d] = select(score, k, ind, ind_cap=1)
            w25[d] = select(score, k, ind, w_cap=0.25, pos=POS[profile])
            # 行业贝塔中性：只保留 20 日行业动量 >= 全行业中位的行业
            im = ind_mom.get(d, {})
            if im:
                med = float(np.median(list(im.values())))
                ok = {i for i, v in im.items() if v >= med}
                mom[d] = select(score, k, ind, mom_ok=ok)
                c2mom[d] = select(score, k, ind, ind_cap=2, mom_ok=ok)
            else:
                mom[d] = base[d]
                c2mom[d] = c2[d]

        for name, sel in (("base(现状)", base), ("count<=2", c2), ("count<=1", c1),
                          ("weight<=25%", w25), ("mom>median", mom),
                          ("count<=2+mom", c2mom)):
            st = daily_stats(sel, pred, fwd, ind, profile, usable)
            print(f"\n  -- {name} --")
            for key, label in (("gross_mkt", "毛alpha vs全市场中位"),
                               ("track_med", "轨内alpha vs同轨中位"),
                               ("ind_neutral", "行业中性alpha(选股)"),
                               ("chosen_ind_beta", "所选行业beta vs全市场")):
                s = summarize(st[key])
                if s["mean"] is None:
                    print(f"     {label:22s} n={s['n']}")
                else:
                    print(f"     {label:22s} n={s['n']:2d} mean={s['mean']:+.2%} "
                          f"t={s['t']:+.2f} win={s['win']:.0%}")
            # 组合层面：多少天选到同行业多只
            dup = sum(1 for d in usable
                      if len(sel[d]) - len({ind.get(s, "?") for s in sel[d]}) > 0)
            print(f"     {'同日同行业多只的日数':22s} {dup}/{len(usable)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
