"""最小规模生产样本冒烟 + f_industry_code gain 对照（P0-1 验收第 3 条）。

只读连接生产库（mode=ro），取 50 只 × 20 个交易日 = 1000 行真实样本：
- 用 aiq.features.pipeline.compute_features_bulk 复算真实特征（feature_table 为空）；
- make_labels(h=20) + 手工生成 ret_fwd_ind_neutral（与 train.py 同口径）；
- 10 棵树 / 1 seed / binary_median 训练一次，验证不崩；
- 分别用「旧口径（仅 date 分组）」与「修复口径（date+行业，<5 回退）」训练，
  对比 f_industry_code 的 gain 排名/占比。

用法：python research/_tmp_probe_prod_mini.py
"""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DB = "file:E:/aiq-portable/data/aiq.db?mode=ro"

N_SYMBOLS = 200
N_DATES = 5
H = 20
PARAMS = {"n_estimators": 10, "learning_rate": 0.1, "num_leaves": 7,
          "min_child_samples": 20, "seed": 42}


def load_prod_sample():
    con = sqlite3.connect(DB, uri=True)
    con.row_factory = sqlite3.Row
    syms = [r["symbol"] for r in con.execute(
        "SELECT symbol FROM instrument WHERE status='active' "
        "AND industry IS NOT NULL AND industry!='' AND symbol NOT LIKE '8%' "
        "AND symbol NOT LIKE '4%' ORDER BY symbol LIMIT ?", (N_SYMBOLS,))]
    q = ",".join("?" * len(syms))
    end = con.execute("SELECT MAX(trade_date) FROM daily_bar").fetchone()[0]
    start = "2023-06-01"
    bars = {}
    for sym in syms:
        rows = con.execute(
            "SELECT symbol, trade_date, open, high, low, close, volume, amount, "
            "limit_up, limit_down, suspended FROM daily_bar WHERE symbol=? "
            "AND data_version='v1' AND trade_date>=? AND trade_date<=? "
            "ORDER BY trade_date", (sym, start, end)).fetchall()
        if len(rows) < 300:
            continue
        df = pd.DataFrame([dict(r) for r in rows])
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        bars[sym] = df
    idx = pd.DataFrame([dict(r) for r in con.execute(
        "SELECT symbol, trade_date, open, high, low, close, volume, amount, "
        "limit_up, limit_down, suspended FROM daily_bar WHERE symbol='000300' "
        "AND data_version='v1' AND trade_date>=? AND trade_date<=? "
        "ORDER BY trade_date", (start, end))])
    idx["trade_date"] = pd.to_datetime(idx["trade_date"])
    fund = {}
    for sym in bars:
        rows = con.execute(
            "SELECT * FROM fundamental WHERE symbol=? AND data_version='v1'",
            (sym,)).fetchall()
        if rows:
            f = pd.DataFrame([dict(r) for r in rows])
            f["announce_date"] = f["announce_date"].astype(str)
            fund[sym] = f.sort_values("announce_date")
    ind_map = {r["symbol"]: r["industry"] for r in con.execute(
        f"SELECT symbol, industry FROM instrument WHERE symbol IN ({q})", syms)}
    val = {}
    for sym in bars:
        rows = con.execute(
            "SELECT * FROM daily_valuation WHERE symbol=? AND data_version='v1' "
            "AND trade_date>=? AND trade_date<=?", (sym, start, end)).fetchall()
        if rows:
            val[sym] = pd.DataFrame([dict(r) for r in rows])
    con.close()
    return bars, fund, idx, ind_map, val, end


def gains(model_path: str):
    payload = joblib.load(model_path)
    booster = payload["model"].booster_
    s = pd.Series(booster.feature_importance(importance_type="gain"),
                  index=payload["cols"]).sort_values(ascending=False)
    share = s / max(float(s.sum()), 1e-12)
    return share


def main() -> None:
    t0 = time.time()
    bars, fund, idx, ind_map, val, end = load_prod_sample()
    print(f"载入 {len(bars)} 只 × 窗口至 {end}（{time.time() - t0:.1f}s）")
    from aiq.features.pipeline import build_industry_momentum, compute_features_bulk
    from aiq.ml import labels as L
    from aiq.ml.lgb_model import train
    from aiq.ml.labels import make_labels

    feats = compute_features_bulk(
        bars, fund, "probe", index_bars=idx, industry_map=ind_map,
        valuation_by_symbol=val,
        industry_momentum_by_date=build_industry_momentum(bars, ind_map))
    print(f"特征表 {feats.shape}（{time.time() - t0:.1f}s）")
    cost = 2 * 0.00025 + 0.0005 + 2 * 0.001
    lab = make_labels(feats, bars, H, 0.03, cost_rate=cost)
    lab["ret_fwd_ind_neutral"] = (
        lab["ret_fwd_excess"]
        - lab.groupby(["date", "f_industry_code"])["ret_fwd_excess"].transform("mean"))
    # 先剔无标签行（最近 h 日没有前向收益），再取最近 N 个有标签交易日
    ok = lab[lab["ret_fwd_ind_neutral"].notna()].copy()
    dates = sorted(ok["date"].astype(str).unique())
    use_dates = dates[-N_DATES:]
    sub = ok[ok["date"].astype(str).isin(use_dates)].copy()
    # 取 50 只（有特征的）→ 尽量贴近 1000 行
    keep_syms = sorted(sub["symbol"].astype(str).unique())[:N_SYMBOLS]
    sub = sub[sub["symbol"].astype(str).isin(keep_syms)].reset_index(drop=True)
    print(f"样本 {sub.shape} 日期 {use_dates[0]} ~ {use_dates[-1]} "
          f"行业数 {sub['f_industry_code'].nunique()}")
    cut = int(len(use_dates) * 0.7)
    tr_dates, va_dates = use_dates[:cut], use_dates[cut:]
    tr = sub[sub["date"].astype(str).isin(tr_dates)].reset_index(drop=True)
    va = sub[sub["date"].astype(str).isin(va_dates)].reset_index(drop=True)
    print(f"train {len(tr)} / valid {len(va)}")

    out = Path(tempfile.mkdtemp())
    kw = dict(target_col="ret_fwd_ind_neutral", fit_labels="binary_median",
              categorical_feature=["f_industry_code"], industry_map=ind_map,
              n_seeds=1, label_col="y_buy_q")
    art_new = train(tr, va, dict(PARAMS), "mini_new", out, **kw)
    print("NEW metrics:", {k: art_new.metrics.get(k) for k in
                           ("ic_valid", "best_iteration", "median_group",
                            "auc_y_buy", "label_col", "target_col")})
    g_new = gains(art_new.path)

    # 验收要求的形态：10 棵树 / 1 seed / save_artifact=False（不落盘、不写库）
    art_nosave = train(tr, va, dict(PARAMS), "mini_nosave", out,
                       save_artifact=False, **kw)
    print("NOSAVE metrics:", {k: art_nosave.metrics.get(k) for k in
                              ("ic_valid", "best_iteration", "test_days",
                               "eval_protocol", "median_group")})
    assert art_nosave.path == ""
    print("save_artifact=False OK（未落盘）")

    def old_label(df, target_col, industry_col="f_industry_code", min_group_size=5):
        tgt = pd.to_numeric(df[target_col], errors="coerce")
        med = tgt.groupby(df["date"], sort=False).transform("median")
        return ((tgt > med).to_numpy(dtype=np.int8), med,
                {"keys": ["date"], "min_group_size": int(min_group_size),
                 "fallback": None, "n_rows": len(df), "n_fallback_rows": 0,
                 "fallback_share": 0.0, "legacy_date_only": True})

    L.binary_median_label = old_label   # lgb_model 在函数内 import 该名字
    art_old = train(tr, va, dict(PARAMS), "mini_old", out, **kw)
    g_old = gains(art_old.path)
    for name, g in (("OLD(date-only)", g_old), ("NEW(date+industry)", g_new)):
        rank = int(list(g.index).index("f_industry_code")) + 1
        print(f"{name}: f_industry_code gain 排名 {rank}/{len(g)}，占比 "
              f"{g['f_industry_code'] * 100:.2f}%；前 5 = "
              + ", ".join(f"{k}:{v * 100:.1f}%" for k, v in g.head(5).items()))
    print(f"总耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
