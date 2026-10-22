# -*- coding: utf-8 -*-
"""审计 C-2：行业分组规模 / 行业先验标签泄漏 / 除权守卫活跃度 / registry metrics 对照。

只读生产库（?mode=ro）。
"""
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


def part_industry(con):
    print("=" * 78)
    print("A  行业分组规模（instrument 全量 vs active）")
    print("=" * 78)
    for tag, where in (("全量", ""), ("active", " AND status='active'")):
        d = q(con, "SELECT symbol, industry FROM instrument WHERE industry IS NOT NULL "
                   f"AND industry!='' {where}")
        s = d.groupby("industry").size()
        print(f"\n  [{tag}] 股票 {len(d)} / 行业 {len(s)}")
        print("  行业规模分位: " + "  ".join(
            f"p{q_}%={s.quantile(q_/100):.0f}" for q_ in (1, 5, 10, 25, 50, 75, 90)))
        print(f"  只有 1 只的行业 {int((s == 1).sum())} 个（覆盖 {int(s[s == 1].sum())} 只）；"
              f"2 只 {int((s == 2).sum())} 个；3 只 {int((s == 3).sum())} 个")
        print(f"  规模 <5 的行业 {int((s < 5).sum())} 个，覆盖 "
              f"{s[s < 5].sum()} 只（占 {s[s < 5].sum()/len(d)*100:.1f}%）")
        print(f"  规模 <10 的行业 {int((s < 10).sum())} 个，覆盖 "
              f"{s[s < 10].sum()} 只（占 {s[s < 10].sum()/len(d)*100:.1f}%）")


def part_guard(con):
    print()
    print("=" * 78)
    print("B  除权/跳变守卫活跃度（分板块）")
    print("=" * 78)
    syms = q(con, "SELECT DISTINCT symbol FROM daily_bar WHERE symbol LIKE '688%' "
                  f"OR symbol LIKE '300%' OR symbol LIKE '600%' ORDER BY symbol")
    syms = syms["symbol"].tolist()[::12][:180]
    ph = ",".join("?" * len(syms))
    bars = q(con, f"SELECT symbol, trade_date, close FROM daily_bar "
                  f"WHERE symbol IN ({ph}) ORDER BY symbol, trade_date", tuple(syms))
    n_any = 0
    n_sym = 0
    tot_days = 0
    per_board = {}
    for s, g in bars.groupby("symbol"):
        c = g["close"].astype(float).to_numpy()
        if len(c) < 60:
            continue
        dr = np.abs(c[1:] / c[:-1] - 1.0)
        k = int((dr > 0.21).sum())
        tot_days += len(dr)
        n_sym += 1
        n_any += k
        bd = "688" if s.startswith("688") else ("300" if s.startswith("300") else "600")
        per_board.setdefault(bd, [0, 0])
        per_board[bd][0] += k
        per_board[bd][1] += len(dr)
    print(f"  抽样 {n_sym} 只 / {tot_days} 个日收益；|日收益|>21% 的 bar {n_any} 个 "
          f"（{n_any/max(tot_days,1)*100:.4f}%）")
    for bd, (k, t) in sorted(per_board.items()):
        print(f"    板块 {bd}: {k} / {t} = {k/max(t,1)*100:.4f}%")
    print("  含义：命中率≈0 → labels.forward_returns 的 hold_jump 守卫在当前 qfq 数据上不触发")


def part_full(con):
    print()
    print("=" * 78)
    print("C  全universe 标签核查（2023-06 起，含行业先验 AUC）")
    print("=" * 78)
    from aiq.ml.labels import forward_returns
    from sklearn.metrics import roc_auc_score

    act = q(con, "SELECT symbol FROM instrument WHERE status='active' "
                 "AND industry IS NOT NULL AND industry!=''")
    imap = dict(q(con, "SELECT symbol, industry FROM instrument "
                      "WHERE industry IS NOT NULL AND industry!=''")
                .itertuples(index=False))
    syms = act["symbol"].astype(str).tolist()
    ph = ",".join("?" * len(syms))
    bars = q(con, f"SELECT symbol, trade_date, open, close FROM daily_bar "
                  f"WHERE symbol IN ({ph}) AND trade_date>='2023-06-01' "
                  f"ORDER BY symbol, trade_date", tuple(syms))
    bars["trade_date"] = pd.to_datetime(bars["trade_date"])
    print(f"  日线 {len(bars)} 行 / {bars['symbol'].nunique()} 只")
    recs = []
    for s, g in bars.groupby("symbol", sort=False):
        g = g.sort_values("trade_date")
        dts = g["trade_date"].to_numpy()
        fwd = forward_returns({s: g[["trade_date", "open", "close"]].reset_index(drop=True)},
                              H, cost_rate=COST)
        d2, ret, _ = fwd[s]
        recs.append(pd.DataFrame({"symbol": s, "date": d2, "ret_fwd": ret}))
    df = pd.concat(recs, ignore_index=True)
    df = df[df["ret_fwd"].notna()].reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["industry"] = df["symbol"].map(imap)
    n0 = len(df)
    df = df.dropna(subset=["industry"]).copy()
    print(f"  带标签 {n0} 行；行业缺失剔除 {n0-len(df)}；剩 {len(df)} 行 / "
          f"{df['date'].nunique()} 日 / {df['symbol'].nunique()} 只 / "
          f"{df['industry'].nunique()} 行业")

    gsz = df.groupby(["date", "industry"])["symbol"].transform("size")
    df["gsz"] = gsz
    print("\n  (日,行业) 组内股票数分布：")
    for lo, hi in ((1, 1), (2, 2), (3, 4), (5, 9), (10, 19), (20, 10 ** 6)):
        m = (df["gsz"] >= lo) & (df["gsz"] <= hi)
        print(f"    n∈[{lo},{hi}]: 组 {df.loc[m].groupby(['date','industry']).ngroups:>7}  "
              f"行 {int(m.sum()):>9} ({m.mean()*100:5.1f}%)")

    df["excess"] = df["ret_fwd"] - df.groupby("date")["ret_fwd"].transform("mean")
    df["tgt"] = df["excess"] - df.groupby(["date", "industry"])["excess"].transform("mean")
    df["med"] = df.groupby("date")["tgt"].transform("median")
    df["y_global"] = (df["tgt"] > df["med"]).astype(int)
    print(f"\n  单股行业(n=1)样本的 tgt 绝对值最大 = "
          f"{df.loc[df['gsz']==1,'tgt'].abs().max():.3e}（应为 0：去均值把自己减掉了）")
    y1 = df.loc[df["gsz"] == 1, "y_global"]
    print(f"  单股行业(n=1)样本的标签正例率 = {y1.mean()*100:.2f}% "
          f"（n={len(y1)}；若显著≠48.96% 说明标签被系统性污染）")
    if (df["gsz"] == 2).any():
        y2 = df.loc[df["gsz"] == 2, "y_global"]
        print(f"  双股行业(n=2)样本的标签正例率 = {y2.mean()*100:.2f}%（n={len(y2)}）")

    # 行业先验作为唯一预测子的 AUC：度量"标签保留了多少行业身份信息"
    prior = df.groupby("industry")["y_global"].transform("mean")
    auc_ind = roc_auc_score(df["y_global"], prior)
    print(f"\n  行业先验单变量 AUC（y_global ~ 行业中该标签的历史正例率）= {auc_ind:.4f}")
    prior2 = df.groupby(["date", "industry"])["y_global"].transform("mean")
    print(f"  （对照：y_byind 用行业自身中位数阈值时，该 AUC 必然 = 0.5）")
    # 逐日截面内：行业先验对 y_global 的 AUC（更严格——去掉时间漂移）
    aucs = []
    for _, g in df.groupby("date"):
        if g["industry"].nunique() < 10:
            continue
        p = g["industry"].map(df.groupby("industry")["y_global"].mean())
        if p.nunique() < 2:
            continue
        aucs.append(roc_auc_score(g["y_global"], p))
    print(f"  逐日截面 AUC(行业先验) 均值 = {np.mean(aucs):.4f}（{len(aucs)} 日）")


def part_registry(con):
    print()
    print("=" * 78)
    print("D  model_registry 指标与代码口径对照（只读）")
    print("=" * 78)
    r = q(con, "SELECT model_version, regime, status, trained_at, train_end_date, "
               "metrics_json, params_json FROM model_registry WHERE kind='lgb' "
               "ORDER BY trained_at DESC")
    print(f"  共 {len(r)} 条 lgb 注册记录；按 trained_at 降序前 6 条：")
    for _, x in r.head(6).iterrows():
        try:
            m = json.loads(x["metrics_json"] or "{}")
        except Exception:
            m = {}
        cv = (m.get("cv") or {})
        print(f"\n  {x['model_version']}  regime={x['regime']}  status={x['status']}  "
              f"train_end={x['train_end_date']}")
        print(f"    ic_valid={m.get('ic_valid')}  icir_valid={m.get('icir_valid')}  "
              f"ic_days={m.get('ic_days')}  auc_y_buy={m.get('auc_y_buy')}")
        print(f"    best_iteration={m.get('best_iteration')}  "
              f"by_seed={m.get('best_iteration_by_seed')}  "
              f"spread={m.get('best_iteration_spread')}")
        print(f"    degenerate={m.get('degenerate')}  n_distinct={m.get('n_distinct_pred')}  "
              f"std_pred={m.get('std_pred')}  mae={m.get('mae')}")
        print(f"    objective={m.get('objective')}  n_seeds={m.get('n_seeds')}  "
              f"engine={m.get('engine')}  refit={m.get('refit')}  "
              f"refit_n_est={m.get('refit_n_estimators')}  "
              f"tree_src={m.get('refit_tree_count_source')}")
        print(f"    cv: folds={cv.get('folds')} ic_mean={cv.get('ic_mean')} "
              f"icir_mean={cv.get('icir_mean')} auc_mean={cv.get('auc_mean')} "
              f"best_iteration_by_fold={cv.get('best_iteration_by_fold')} "
              f"cv.best_iteration={cv.get('best_iteration')}")
    # active 三件套
    act = q(con, "SELECT model_version, regime, trained_at FROM model_registry "
                 "WHERE kind='lgb' AND status='active' ORDER BY regime")
    print(f"\n  当前 active: {act.to_dict('records')}")
    # 各 regime 的样本量没有落库；但可看 ic_days 推断验证窗口
    print("\n  注：train.py 未把 regime 桶的样本行数写入 metrics —— 桶内样本量不可审计")


if __name__ == "__main__":
    con = load_conn()
    part_industry(con)
    part_guard(con)
    part_full(con)
    part_registry(con)
    con.close()
