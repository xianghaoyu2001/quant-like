# -*- coding: utf-8 -*-
"""审计 C-3：组规模→正例率偏置 / regime 桶样本量 / registry 可审计性。只读。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd

DB = "E:/aiq-portable/data/aiq.db"
H = 20
COST = 0.003


def load_conn():
    import sqlite3
    return sqlite3.connect(f"file:{DB}?mode=ro", uri=True)


def q(con, sql, params=()):
    return pd.read_sql_query(sql, con, params=params)


def main():
    con = load_conn()
    from aiq.ml.labels import forward_returns
    from aiq.signals.regime import detect_regime

    imap = dict(q(con, "SELECT symbol, industry FROM instrument "
                      "WHERE industry IS NOT NULL AND industry!=''").itertuples(index=False))
    syms = list(imap)
    ph = ",".join("?" * len(syms))
    bars = q(con, f"SELECT symbol, trade_date, open, close FROM daily_bar "
                  f"WHERE symbol IN ({ph}) AND trade_date>='2023-06-01' "
                  f"ORDER BY symbol, trade_date", tuple(syms))
    bars["trade_date"] = pd.to_datetime(bars["trade_date"])
    recs = []
    for s, g in bars.groupby("symbol", sort=False):
        g = g.sort_values("trade_date")
        fwd = forward_returns({s: g[["trade_date", "open", "close"]].reset_index(drop=True)},
                              H, cost_rate=COST)
        d2, ret, _ = fwd[s]
        recs.append(pd.DataFrame({"symbol": s, "date": d2, "ret_fwd": ret}))
    df = pd.concat(recs, ignore_index=True)
    df = df[df["ret_fwd"].notna()].reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["industry"] = df["symbol"].map(imap)
    df = df.dropna(subset=["industry"]).copy()
    df["excess"] = df["ret_fwd"] - df.groupby("date")["ret_fwd"].transform("mean")
    df["tgt"] = df["excess"] - df.groupby(["date", "industry"])["excess"].transform("mean")
    df["med"] = df.groupby("date")["tgt"].transform("median")
    df["y"] = (df["tgt"] > df["med"]).astype(int)
    df["gsz"] = df.groupby(["date", "industry"])["symbol"].transform("size")

    print("=" * 78)
    print("E  组规模 → 正例率（binary_median 在全市场阈值下的结构性偏置）")
    print("=" * 78)
    print(f"  全样本正例率 = {df['y'].mean()*100:.2f}%（{len(df)} 行）")
    print(f"  {'组内股票数':<12}{'行数':>10}{'占比':>8}{'正例率':>9}{'tgt均值':>11}")
    for lo, hi in ((1, 1), (2, 2), (3, 4), (5, 9), (10, 19), (20, 49), (50, 10 ** 6)):
        m = (df["gsz"] >= lo) & (df["gsz"] <= hi)
        if m.sum() == 0:
            continue
        print(f"  [{lo:>3},{hi if hi < 10**6 else '+∞':<4}]{'':<4}{int(m.sum()):>10}"
              f"{m.mean()*100:>7.1f}%{df.loc[m,'y'].mean()*100:>8.1f}%"
              f"{df.loc[m,'tgt'].mean():>11.5f}")
    print("  → 正例率随组规模系统性下降：小行业（n≤4）被系统性标成 1，"
          "与行业规模负相关（A 股小市值效应的镜像）")

    print()
    print("=" * 78)
    print("F  regime 分桶样本量（detect_regime 全历史重放，zt 腿缺失=与训练同口径）")
    print("=" * 78)
    idx = q(con, "SELECT trade_date, close FROM daily_bar WHERE symbol='000300' "
                 "ORDER BY trade_date")
    idx["trade_date"] = pd.to_datetime(idx["trade_date"]).dt.strftime("%Y-%m-%d")
    idx = idx.sort_values("trade_date").reset_index(drop=True)
    # 宽度：全市场当日上涨占比（与 build_market_state 的 bars_by_symbol 分支同口径）
    ret1 = bars.sort_values(["symbol", "trade_date"]).copy()
    ret1["ret"] = ret1.groupby("symbol")["close"].pct_change()
    br = ret1.groupby("trade_date")["ret"].apply(lambda x: float((x > 0).mean()))
    br.index = br.index.strftime("%Y-%m-%d") if hasattr(br.index, "strftime") else br.index
    br_map = {str(k)[:10]: v for k, v in br.items()}
    regs = {}
    for i, d in enumerate(idx["trade_date"]):
        if i < 70:
            continue
        regs[d] = detect_regime(idx.iloc[:i + 1], breadth=br_map.get(d), zt_avg=None)
    rs = pd.Series(regs)
    print(f"  指数全历史 {len(idx)} 日；可判 regime {len(rs)} 日")
    print("  分布：" + "  ".join(f"{k}={v}({v/len(rs)*100:.1f}%)"
                                for k, v in rs.value_counts().items()))
    # 最近 5 年窗口（训练窗口）内
    win = rs[rs.index >= "2021-10-01"]
    print(f"  训练窗口(2021-10 起) {len(win)} 日：" +
          "  ".join(f"{k}={v}({v/len(win)*100:.1f}%)"
                    for k, v in win.value_counts().items()))
    lab_dates = sorted(df["date"].unique())
    inwin = [d for d in lab_dates if d in regs]
    wl = rs.reindex(inwin).dropna()
    rows_by_reg = df[df["date"].isin(wl.index)].groupby(
        df["date"].map(wl)).size()
    print(f"  带标签样本按 regime 分桶行数：{rows_by_reg.to_dict()}")
    print(f"  → bull/bear 桶的验证集（末 20% 窗口内的对应 regime 日）行数量级："
          f"约 {int(rows_by_reg.get('bull',0)*0.2):,} / {int(rows_by_reg.get('bear',0)*0.2):,}")

    print()
    print("=" * 78)
    print("G  registry 可审计性")
    print("=" * 78)
    r = q(con, "SELECT model_version, status, params_json, metrics_json FROM model_registry "
               "WHERE kind='lgb' ORDER BY trained_at DESC LIMIT 1").iloc[0]
    m = json.loads(r["metrics_json"])
    print(f"  {r['model_version']}  metrics_json 键：\n   {sorted(m)}")
    print(f"  是否含 target_col / label_h / label_industry_neutral / fit_labels："
          f"{[k for k in ('target_col','label_h','label_industry_neutral','fit_labels') if k in m]}")
    p = json.loads(r["params_json"])
    print(f"  params_json 键：{sorted(p)}")
    cnt = q(con, "SELECT status, COUNT(*) n FROM model_registry WHERE kind='lgb' GROUP BY status")
    print(f"\n  status 分布：{cnt.to_dict('records')}")
    print(f"  从未 retired：'active' 记录 {int(cnt.loc[cnt['status']=='active','n'].sum())} 条 ——"
          f" 任何 SQL `WHERE status='active'` 的消费者都会拿到任意一条")


if __name__ == "__main__":
    main()
