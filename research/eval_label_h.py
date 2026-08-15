"""label_h（信号持有期）敏感性评估。

label_h 同时决定三件事：标签窗口（前向收益）、回测调仓周期（engine rebalance_every
缺省取 label_h）、walk-forward 缓冲。这是模型最核心的结构超参（当前=5）。

本脚本：特征只算一次（与 h 无关），对每个 h 重新 make_labels + 时序切分 + 训练，
报告验证集 rank IC / ICIR。目的：确认 h=5 是否仍是信号最强的持有期。

运行：python research/eval_label_h.py [--max-symbols 300] [--n-estimators 600] [--hs 3,5,10,20]
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from aiq.config import load_config  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402
from aiq.features.pipeline import compute_features_bulk  # noqa: E402
from aiq.ml import lgb_model, registry  # noqa: E402
from aiq.ml.labels import make_labels  # noqa: E402


def _daily_ic(df, pred_col, tgt_col):
    ics = []
    for _, g in df.groupby("date"):
        if len(g) < 30:
            continue
        ic, _ = spearmanr(g[pred_col], g[tgt_col])
        if not np.isnan(ic):
            ics.append(ic)
    if not ics:
        return float("nan"), float("nan")
    m = float(np.mean(ics))
    s = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
    return m, (m / s if s > 1e-12 else 0.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-symbols", type=int, default=300)
    ap.add_argument("--n-estimators", type=int, default=600)
    ap.add_argument("--hs", type=str, default="3,5,10,20")
    args = ap.parse_args()
    hs = [int(x) for x in args.hs.split(",")]

    cfg = load_config()
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = registry.current_data_version()
    t0 = time.time()

    symbols = [r["symbol"] for r in store.query(
        "SELECT symbol FROM daily_bar WHERE data_version=? GROUP BY symbol "
        "HAVING COUNT(*)>900", (dv,))][:args.max_symbols]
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
            "SELECT * FROM fundamental WHERE symbol=? AND data_version=?", (sym, dv)))
        if not f.empty:
            f["announce_date"] = f["announce_date"].astype(str)
            fund_by_symbol[sym] = f.sort_values("announce_date")
    idx_rows = store.load_bars("000300", dv)
    index_bars = pd.DataFrame(idx_rows) if len(idx_rows) > 100 else None
    if index_bars is not None:
        index_bars["trade_date"] = pd.to_datetime(index_bars["trade_date"])

    print("构建特征表（与 h 无关，只算一次）...")
    features = compute_features_bulk(bars_by_symbol, fund_by_symbol, "lh",
                                     index_bars=index_bars)
    print(f"  特征 {len(features)} 行（{time.time()-t0:.0f}s）")

    params = dict(cfg["ml"]["lgb_params"])
    params["n_estimators"] = args.n_estimators
    tmp_dir = pathlib.Path(cfg["paths"]["data_dir"]) / "models"

    import lightgbm as lgb
    print(f"\n{'label_h':<10}{'验证IC':>9}{'ICIR':>8}{'样本行':>10}")
    print("-" * 40)
    for h in hs:
        labeled = make_labels(features, bars_by_symbol, h, cfg["ml"]["label_threshold"])
        labeled = labeled[labeled["ret_fwd_excess"].notna()].reset_index(drop=True)
        dates = sorted(labeled["date"].unique())
        cut = int(len(dates) * 0.8)
        train_df = labeled[labeled["date"].isin(set(dates[:max(cut - h, 1)]))]
        valid_df = labeled[labeled["date"].isin(set(dates[cut + h:]))]
        cols = lgb_model.dropna_cols(train_df)
        tx = train_df[cols].astype("float32")
        vx = valid_df[cols].astype("float32")
        fillers = {c: float(tx[c].mean()) for c in cols if tx[c].isna().any()}
        for c, fv in fillers.items():
            tx[c] = tx[c].fillna(fv)
            vx[c] = vx[c].fillna(fv)
        yt = train_df["ret_fwd_excess"].astype(float)
        yv = valid_df["ret_fwd_excess"].astype(float)
        mu, sd = float(np.nanmean(yt)), float(np.nanstd(yt)) or 1.0
        yt = np.clip(yt, mu - 3 * sd, mu + 3 * sd)
        yv = np.clip(yv, mu - 3 * sd, mu + 3 * sd)
        extra = {k: v for k, v in params.items()
                 if k not in ("n_estimators", "objective", "early_stopping_rounds")}
        model = lgb.LGBMRegressor(n_estimators=params["n_estimators"], objective="regression",
                                  verbose=-1, early_stopping_rounds=300, **extra)
        model.fit(tx, yt, eval_set=[(vx, yv)])
        pred = model.predict(vx)
        vdf = pd.DataFrame({"date": valid_df["date"], "pred": pred, "tgt": yv}).dropna()
        ic, icir = _daily_ic(vdf, "pred", "tgt")
        print(f"{h:<10}{ic:>9.4f}{icir:>8.3f}{len(labeled):>10}")

    print(f"\n总耗时 {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
