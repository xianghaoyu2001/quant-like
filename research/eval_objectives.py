# -*- coding: utf-8 -*-
"""目标函数公平对比实验（M7）：regression / binary / lambdarank ± 叶数变体。

协议（回应"ICIR 低或因回归标签对极端收益敏感"+LambdaRank 建议）：
- 同一特征表、同一 80/20 日期切分、同预算（lr×轮数、无早停）
- 四变体：reg_l63(现行基线) / reg_l31(浅叶) / binary(日截面中位数二分类) /
  ranker(lambdarank 五档分位, 按日期分组)
- 统一评审：验证集逐日 spearman 均值在各检查点的轨迹与峰值（与注册指标同定义）
用法: python research/eval_objectives.py [--max-symbols 300] [--rounds 400] [--smoke]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from aiq.config import load_config  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402
from aiq.features.pipeline import compute_features_bulk  # noqa: E402
from aiq.ml import registry  # noqa: E402
from aiq.ml.labels import make_labels  # noqa: E402


def daily_mean_ic(y: np.ndarray, p: np.ndarray, d: np.ndarray,
                  min_group: int = 30) -> float:
    dfv = pd.DataFrame({"y": y, "p": p, "d": d})
    ics = []
    for _, g in dfv.groupby("d"):
        if len(g) < min_group or np.std(g["p"].values) < 1e-12:
            continue
        r = spearmanr(g["p"].values, g["y"].values)[0]
        if np.isfinite(r):
            ics.append(float(r))
    return float(np.mean(ics)) if ics else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-symbols", type=int, default=300)
    ap.add_argument("--rounds", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--label-h", type=int, default=0,
                    help=">0 时覆盖 cfg 的 label_h（终局验证用 h=20）")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.max_symbols, args.rounds = 60, 80

    cfg = load_config()
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"])
                        / cfg["paths"]["db_file"])
    dv = registry.current_data_version()

    symbols = [r["symbol"] for r in store.query(
        "SELECT symbol FROM daily_bar WHERE data_version=? GROUP BY symbol "
        "HAVING COUNT(*)>900", (dv,))][: args.max_symbols]
    bars_by_symbol: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        df = pd.DataFrame(store.load_bars(sym, dv))
        if df.empty:
            continue
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        bars_by_symbol[sym] = df.sort_values("trade_date").reset_index(drop=True)
    fund_by_symbol: dict[str, pd.DataFrame] = {}
    for sym in bars_by_symbol:
        f = pd.DataFrame(store.query(
            "SELECT * FROM fundamental WHERE symbol=? AND data_version=?",
            (sym, dv)))
        if not f.empty:
            f["announce_date"] = f["announce_date"].astype(str)
            fund_by_symbol[sym] = f.sort_values("announce_date")
    idx_rows = store.load_bars("000300", dv)
    index_bars = pd.DataFrame(idx_rows) if len(idx_rows) > 100 else None
    if index_bars is not None:
        index_bars["trade_date"] = pd.to_datetime(index_bars["trade_date"])

    print(">> 特征构建…", flush=True)
    # M4 行业动量接线（终局验证要求"全特征"）：全市场口径构建，与生产同惯例
    from aiq.data.industry import load_industry_map  # noqa: E402
    from aiq.features.pipeline import build_industry_momentum  # noqa: E402
    imap = load_industry_map(store)
    mom = build_industry_momentum(bars_by_symbol, imap)
    features = compute_features_bulk(bars_by_symbol, fund_by_symbol, "obj",
                                     index_bars=index_bars,
                                     industry_map=imap,
                                     industry_momentum_by_date=mom)
    print(f"  特征 {len(features)} 行 x {len(features.columns)} 列", flush=True)

    label_h_eff = int(args.label_h) if args.label_h > 0 else int(cfg["ml"]["label_h"])
    print(f">> 标签视野 h={label_h_eff}", flush=True)
    labeled = make_labels(features, bars_by_symbol,
                          label_h_eff,
                          float(cfg["ml"]["label_threshold"]))
    labeled["y_buy"] = 0.0
    labeled = labeled[labeled["ret_fwd_excess"].notna()].reset_index(drop=True)
    dates = sorted(labeled["date"].unique())
    cut = int(len(dates) * 0.8)
    tr_dates, va_dates = set(dates[:cut]), set(dates[cut:])
    tr = labeled[labeled["date"].isin(tr_dates)].reset_index(drop=True)
    va = labeled[labeled["date"].isin(va_dates)].reset_index(drop=True)
    feat_cols = [c for c in tr.columns if c.startswith("f_")]
    X_tr, X_va = tr[feat_cols].astype("float32"), va[feat_cols].astype("float32")
    y_tr, y_va = tr["ret_fwd_excess"].astype(float), va["ret_fwd_excess"].astype(float)
    d_va = va["date"].astype(str).values
    print(f"训练 {len(tr)} 行 | 验证 {len(va)} 行 | 特征 {len(feat_cols)}", flush=True)

    # ---- 各目标的标签构造 ----
    # binary: 当日截面前向收益 > 中位数 → 1（相对概念，无时间泄漏）
    med = tr.groupby("date")["ret_fwd_excess"].transform("median")
    yb_tr = (tr["ret_fwd_excess"] > med).astype(int)
    medv = va.groupby("date")["ret_fwd_excess"].transform("median")
    yb_va = (va["ret_fwd_excess"] > medv).astype(int)
    # ranker: 当日五档分位 0..4（组内分位仅用同日截面，无时间泄漏）
    def grade_labels(frame: pd.DataFrame) -> pd.Series:
        pct = frame.groupby("date")["ret_fwd_excess"].rank(pct=True)
        return (pct * 4).round().clip(0, 4).astype(int)

    yr_tr = grade_labels(tr)
    yr_va = grade_labels(va)
    sort_tr = tr.sort_values(["date", "symbol"])
    sort_va = va.sort_values(["date", "symbol"])
    grp_tr = sort_tr.groupby("date")["symbol"].count().to_numpy()
    grp_va = sort_va.groupby("date")["symbol"].count().to_numpy()

    BASE = {"learning_rate": args.lr, "num_leaves": 63, "max_depth": 6,
            "min_child_samples": 100, "feature_fraction": 0.8,
            "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l1": 10.0,
            "lambda_l2": 10.0, "seed": 42, "verbose": -1, "metric": "None",
            "n_jobs": 8}
    CKPT = [50, 100, 150, 200, 250, 300, 350, args.rounds]

    def eval_curve(predict_at):
        """检查点双指标：逐日IC均值 + ICIR（部署门槛以 ICIR 择峰，IC≥0.10 联合判定）。
        predict_at(i) 返回第 i 轮模型在验证集上的打分数组（binary/lambdarank
        的原生 Booster.predict 已自带概率/得分语义）。"""
        curve = []
        best = (-9.9, 0.0, 0)
        for i in CKPT:
            p = np.asarray(predict_at(i), dtype=float)
            dfv = pd.DataFrame({"y": np.asarray(y_va),
                                "p": p, "d": d_va})
            ics = []
            for _, g in dfv.groupby("d"):
                if len(g) < 30 or np.std(g["p"].values) < 1e-12:
                    continue
                r = spearmanr(g["p"].values, g["y"].values)[0]
                if np.isfinite(r):
                    ics.append(float(r))
            m = float(np.mean(ics)) if ics else float("nan")
            sd = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
            icir = (m / sd) if sd > 1e-12 else 0.0
            curve.append((i, round(m, 4), round(icir, 3)))
            if m >= 0.10 and icir > best[1]:
                best = (m, icir, i)
        return {"curve": curve,
                "best_daily_ic": round(best[0], 4),
                "best_icir": round(best[1], 3),
                "best_iter": best[2]}

    results: dict[str, dict] = {}

    print("\n== A. regression num_leaves=63（现行基线） ==", flush=True)
    bA = lgb.train(dict(BASE, objective="regression"),
                   lgb.Dataset(X_tr, label=y_tr), num_boost_round=args.rounds,
                   callbacks=[lgb.log_evaluation(0)])
    results["reg_l63_现行"] = eval_curve(
        lambda i: bA.predict(X_va, num_iteration=i))

    print("== B. regression num_leaves=31（浅叶变体） ==", flush=True)
    bB = lgb.train(dict(BASE, objective="regression", num_leaves=31),
                   lgb.Dataset(X_tr, label=y_tr), num_boost_round=args.rounds,
                   callbacks=[lgb.log_evaluation(0)])
    results["reg_l31_浅叶"] = eval_curve(
        lambda i: bB.predict(X_va, num_iteration=i))

    print("== C. binary 当日中位数二分类（概率打分；原生 Booster.predict 即概率） ==",
          flush=True)
    bC = lgb.train(dict(BASE, objective="binary"),
                   lgb.Dataset(X_tr, label=yb_tr.values),
                   num_boost_round=args.rounds,
                   callbacks=[lgb.log_evaluation(0)])
    results["binary_跑赢中位数"] = eval_curve(
        lambda i: bC.predict(X_va, num_iteration=i))

    print("== D. lambdarank 五档分位（按日期分组） ==", flush=True)
    Xr_tr = X_tr.loc[sort_tr.index]
    yr_tr_o = yr_tr.loc[sort_tr.index]
    Xr_va = X_va.loc[sort_va.index]
    yr_va_o = yr_va.loc[sort_va.index]
    dtrain = lgb.Dataset(Xr_tr, label=yr_tr_o.values,
                         group=grp_tr)
    dvalid = lgb.Dataset(Xr_va, label=yr_va_o.values, group=grp_va,
                         reference=dtrain)
    bD = lgb.train(dict(BASE, objective="lambdarank",
                        label_gain=[0, 1, 3, 7, 15]),
                   dtrain, num_boost_round=args.rounds,
                   valid_sets=[dvalid], callbacks=[lgb.log_evaluation(0)])

    # 预测产生于排序序，映射回原行序再评估（与 A/B/C 同一评审数组）
    def ranker_pred(i: int) -> np.ndarray:
        return (pd.Series(bD.predict(Xr_va, num_iteration=i),
                          index=sort_va.index)
                .reindex(va.index).values)

    results["lambdarank_五档"] = eval_curve(ranker_pred)

    print()
    print("=" * 64)
    print(f"{'变体':<24}{'最佳逐日IC':>11}{'最佳ICIR':>10}{'峰值轮':>7}")
    print("-" * 56)
    for k, v in results.items():
        print(f"{k:<26}{v['best_daily_ic']:>10.4f}{v['best_icir']:>9.3f}"
              f"{v['best_iter']:>8}")
    gate = results.get("binary_跑赢中位数", {})
    passed = (gate.get("best_daily_ic", 0) >= 0.10
              and gate.get("best_icir", 0) >= 0.6)
    print(f"\n>>> 终局门槛（binary IC≥0.10 且 ICIR≥0.6）: "
          f"{'PASS ✓' if passed else 'FAIL ✗'}"
          f" (ic={gate.get('best_daily_ic')}, icir={gate.get('best_icir')})")

    out = pathlib.Path(cfg["paths"]["data_dir"]) / "eval_objectives_result.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\n结果已写 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
