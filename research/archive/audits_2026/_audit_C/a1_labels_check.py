# -*- coding: utf-8 -*-
"""审计 C-1：标签口径实证核查（只读生产库）。

验证四件事：
  V1  np.convolve 除权守卫索引对齐（win[p+h] vs 暴力逐 p 窗口）
  V2  ret_fwd_excess 减日均值后再减(日,行业)均值 == 单次(日,行业)去均值（代数恒等）
  V3  binary_median（按 date 全市场）在行业中性目标上的实际阈值 & 各类正例率
  V4  板块/行业分组的单股行业 alpha 覆盖率（NaN 行业码比例）

只读：sqlite URI ?mode=ro。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd

DB = "E:/aiq-portable/data/aiq.db"
H = 20
COST = 2 * 0.00025 + 0.0005 + 2 * 0.001  # 与 train.py 同式 = 0.003


def load_conn():
    import sqlite3
    return sqlite3.connect(f"file:{DB}?mode=ro", uri=True)


def q(con, sql, params=()):
    return pd.read_sql_query(sql, con, params=params)


# ---------------- V1: convolve 对齐 ----------------
def brute_hold_jump(closes: np.ndarray, h: int) -> np.ndarray:
    """返回长度 n 的布尔数组：v[p]=True 表示 p 的持有窗口 (p+1, p+1+h] 内有 >21% 单日跳变。"""
    n = len(closes)
    dr = np.abs(closes[1:] / closes[:-1] - 1.0)
    v = np.zeros(n, dtype=bool)
    for p in range(n):
        j0, j1 = p + 1, p + h  # dr 索引闭区间
        if j1 > n - 2:
            break
        v[p] = bool((dr[j0:j1 + 1] > 0.21).any())
    return v


def code_hold_jump(closes: np.ndarray, h: int) -> np.ndarray:
    """完全照抄 labels.forward_returns 第 52-59 行的实现，返回长度 n-h-1 的布尔数组。"""
    n = len(closes)
    dr = np.abs(closes[1:] / closes[:-1] - 1.0)
    win = np.convolve(np.where(dr > 0.21, 1.0, 0.0), np.ones(h, dtype=float), mode="full")[:n]
    return win[h:n - 1] > 0


def v1_align_check(con) -> None:
    print("=" * 78)
    print("V1  np.convolve 除权守卫索引对齐")
    print("=" * 78)
    syms = q(con, "SELECT symbol FROM daily_bar GROUP BY symbol HAVING COUNT(*)>=1500 "
                  "ORDER BY symbol LIMIT 120")["symbol"].tolist()
    bad = 0
    checked = 0
    n_jump_sym = 0
    for s in syms:
        b = q(con, "SELECT trade_date, close FROM daily_bar WHERE symbol=? "
                   "ORDER BY trade_date", (s,))
        if len(b) < H + 5:
            continue
        c = b["close"].astype(float).to_numpy()
        ref = brute_hold_jump(c, H)
        got = code_hold_jump(c, H)
        exp = ref[0:len(got)]
        checked += 1
        if not np.array_equal(exp, got):
            bad += 1
            if bad <= 3:
                d = np.where(exp != got)[0][:5]
                print(f"  MISMATCH {s} at p={d} ref={exp[d]} got={got[d]}")
        if ref.any():
            n_jump_sym += 1
    print(f"  样本 {checked} 只（h={H}）：错位 {bad} 只；含跳变窗口的股票 {n_jump_sym} 只")
    print(f"  结论：{'索引对齐正确 ✓' if bad == 0 else '索引错位 ✗'}")


# ---------------- 主数据 ----------------
def build_frame(con, n_sym: int = 900) -> pd.DataFrame:
    from aiq.ml.labels import forward_returns

    syms = q(con, "SELECT symbol FROM daily_bar WHERE trade_date>='2021-01-01' "
                  "GROUP BY symbol HAVING COUNT(*)>=1000 ORDER BY symbol")["symbol"].tolist()
    # 均匀抽样，覆盖各板块（列表已按代码排序 → 步长抽样保留板块多样性）
    step = max(1, len(syms) // n_sym)
    syms = syms[::step][:n_sym]
    ph = ",".join("?" * len(syms))
    bars = q(con, f"SELECT symbol, trade_date, open, close FROM daily_bar "
                  f"WHERE symbol IN ({ph}) AND trade_date>='2022-01-01' "
                  f"ORDER BY symbol, trade_date", tuple(syms))
    bars["trade_date"] = pd.to_datetime(bars["trade_date"])
    bars_by_symbol = {}
    for s, g in bars.groupby("symbol", sort=False):
        bars_by_symbol[s] = g.rename(columns={"trade_date": "trade_date"}).reset_index(drop=True)
    fwd = forward_returns(bars_by_symbol, H, cost_rate=COST)
    rows = []
    for s, (dts, ret, _vol) in fwd.items():
        if len(dts) == 0:
            continue
        d = pd.to_datetime(dts).strftime("%Y-%m-%d")
        rows.append(pd.DataFrame({"symbol": s, "date": d, "ret_fwd": ret}))
    df = pd.concat(rows, ignore_index=True)
    df = df[df["ret_fwd"].notna()].reset_index(drop=True)
    ind = q(con, "SELECT symbol, industry FROM instrument "
                 "WHERE industry IS NOT NULL AND industry!=''")
    imap = dict(zip(ind["symbol"], ind["industry"]))
    df["industry"] = df["symbol"].map(imap)
    return df, imap


def v2_v3(con) -> None:
    print()
    print("=" * 78)
    print("V2/V3  ret_fwd_excess 双重去均值 + binary_median 阈值实际语义")
    print("=" * 78)
    df, imap = build_frame(con)
    n_all = len(df)
    print(f"  样本 {n_all} 行 / {df['symbol'].nunique()} 只 / "
          f"{df['date'].nunique()} 日 / 行业覆盖 {df['industry'].notna().mean()*100:.2f}%")
    print(f"  行业码缺失（NaN，pandas groupby 会丢组）行数 = "
          f"{int(df['industry'].isna().sum())}（占 {df['industry'].isna().mean()*100:.2f}%）")

    d = df.dropna(subset=["industry"]).copy()
    d["mkt_mean"] = d.groupby("date")["ret_fwd"].transform("mean")
    d["ret_fwd_excess"] = d["ret_fwd"] - d["mkt_mean"]
    d["ind_neutral_double"] = (d["ret_fwd_excess"]
                               - d.groupby(["date", "industry"])["ret_fwd_excess"].transform("mean"))
    d["ind_mean_raw"] = d.groupby(["date", "industry"])["ret_fwd"].transform("mean")
    d["ind_neutral_single"] = d["ret_fwd"] - d["ind_mean_raw"]
    diff = (d["ind_neutral_double"] - d["ind_neutral_single"]).abs()
    print(f"  V2 双重去均值 vs 单次行业去均值：max|diff|={diff.max():.3e} "
          f"mean={diff.mean():.3e} → {'代数恒等 ✓（市场去均值被抵消）' if diff.max() < 1e-6 else '不等 ✗'}")

    # V3: binary_median 按 date 全市场中位数
    y = d["ind_neutral_double"]
    d["med_date"] = d.groupby("date")["ind_neutral_double"].transform("median")
    thr = d.groupby("date")["med_date"].first()
    print(f"  V3 逐日阈值 med_date 分布：mean={thr.mean():+.6f} sd={thr.std():.6f} "
          f"min={thr.min():+.6f} max={thr.max():+.6f}")
    print(f"     阈值绝对值 < 0.002 的日期占比 = {float((thr.abs() < 0.002).mean())*100:.1f}%  "
          f"（说明阈值≈0，标签≈\"跑赢本行业均值\"）")
    d["y_global"] = (y > d["med_date"]).astype(int)
    d["med_ind"] = d.groupby(["date", "industry"])["ind_neutral_double"].transform("median")
    d["y_byind"] = (y > d["med_ind"]).astype(int)
    print(f"     全市场阈值下正例率 = {d['y_global'].mean()*100:.2f}%"
          f"；行业内中位数阈值下 = {d['y_byind'].mean()*100:.2f}%")
    print(f"     两种标签一致率 = {float((d['y_global'] == d['y_byind']).mean())*100:.2f}%")
    agree = (d['y_global'] == d['y_byind']).mean()
    # 每行业正例率离散度（≥2000 样本的行业）——门槛差异带来的行业先验
    g = (d.groupby("industry")
         .agg(n=("y_global", "size"), pos_global=("y_global", "mean"),
              pos_ind=("y_byind", "mean")))
    g = g[g["n"] >= 2000].sort_values("pos_global")
    print(f"     行业数（≥2000 样本）= {len(g)}；正例率(全市场阈值) "
          f"min={g['pos_global'].min()*100:.1f}% max={g['pos_global'].max()*100:.1f}% "
          f"sd={g['pos_global'].std()*100:.2f}pp")
    print(f"     正例率(行业内中位数)     "
          f"min={g['pos_ind'].min()*100:.1f}% max={g['pos_ind'].max()*100:.1f}% "
          f"sd={g['pos_ind'].std()*100:.2f}pp")
    print("     正例率最极端的 5 个行业（全市场阈值口径）：")
    show = pd.concat([g.head(3), g.tail(2)])
    for name, r in show.iterrows():
        print(f"       {name:<10} n={int(r['n']):>7}  pos_global={r['pos_global']*100:5.1f}%"
              f"  pos_ind={r['pos_ind']*100:5.1f}%")

    # 行业规模分布（判断"小行业样本退化"）
    cnt = d.groupby(["date", "industry"]).size()
    print(f"     (日,行业) 组内股票数：median={cnt.median():.0f} "
          f"p10={cnt.quantile(0.1):.0f} p25={cnt.quantile(0.25):.0f} "
          f"组数={len(cnt)} 其中 <5 只占 {float((cnt < 5).mean())*100:.1f}%")


def v4_board(con) -> None:
    print()
    print("=" * 78)
    print("V4  板块样本量（双轨拆分可行性）")
    print("=" * 78)
    rows = q(con, "SELECT symbol, COUNT(*) AS n FROM daily_bar GROUP BY symbol")
    s = rows["symbol"].astype(str)
    board = np.where(s.str.startswith(("688", "689")), "STAR(688/689)",
                     np.where(s.str.startswith(("300", "301", "302")), "ChiNext(300/301)",
                              "Main"))
    t = pd.DataFrame({"board": board, "n": rows["n"]})
    agg = t.groupby("board").agg(只数=("n", "size"), 中位日线=("n", "median"),
                                 总行数=("n", "sum"))
    print(agg.to_string())
    ind = q(con, "SELECT symbol, industry FROM instrument "
                 "WHERE industry IS NOT NULL AND industry!=''")
    if not ind.empty:
        i = ind["symbol"].astype(str)
        ind["board"] = np.where(i.str.startswith(("688", "689")), "STAR",
                                np.where(i.str.startswith(("300", "301", "302")),
                                         "ChiNext", "Main"))
        star = ind[ind["board"] == "STAR"]
        main = ind[ind["board"] == "Main"]
        print(f"\n  行业覆盖：STAR {star['industry'].nunique()} 个行业 / "
              f"{len(star)} 只；Main {main['industry'].nunique()} 个 / {len(main)} 只")
        # STAR 每个行业平均股票数（分板块建模时的组内样本量）
        per = star.groupby("industry").size().sort_values()
        print(f"  STAR 行业内股票数：median={per.median():.0f} min={per.min()} "
              f"max={per.max()}；<10 只的行业 {int((per < 10).sum())}/{len(per)}")
        per2 = main.groupby("industry").size().sort_values()
        print(f"  Main 行业内股票数：median={per2.median():.0f} min={per2.min()} "
              f"max={per2.max()}；<10 只的行业 {int((per2 < 10).sum())}/{len(per2)}")
        both = set(star["industry"]) & set(main["industry"])
        print(f"  双板块共同行业 {len(both)} 个（分层方案可行；"
              f"仅 STAR 有 {len(set(star['industry'])-set(main['industry']))} 个）")


if __name__ == "__main__":
    con = load_conn()
    v1_align_check(con)
    v2_v3(con)
    v4_board(con)
    con.close()
