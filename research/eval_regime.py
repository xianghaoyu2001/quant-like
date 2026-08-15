"""分 regime 训练验证：牛/熊/震荡各训一个模型 vs 单模型。

背景：当前 f_mkt_regime（+1/-1/0）只作为输入特征进单模型，训练全 regime 混一起。
历史注释实证"2026-06/07 高波动熊市里截面 IC 显著衰减"——regime 切换时因子权重
漂移，单一模型被迫折中。本脚本验证：分 regime 训练能否提升 IC。

方法：用 f_mkt_regime 分三组（牛=+1 / 震荡=0 / 熊=-1），每组各自训练+预测，
IC 按各 regime 内自身汇总，与单模型对比。
运行：python research/eval_regime.py [--max-symbols 300] [--n-estimators 600]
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
from aiq.features.pipeline import build_market_state, compute_features_bulk  # noqa: E402
from aiq.ml import lgb_model, registry  # noqa: E402
from aiq.ml.labels import make_labels  # noqa: E402

H = 5


def _daily_ic(df, pred_col, tgt_col):
    ics = []
    for _, g in df.groupby("date"):
        if len(g) < 15:
            continue
        ic, _ = spearmanr(g[pred_col], g[tgt_col])
        if not np.isnan(ic):
            ics.append(ic)
    if not ics:
        return float("nan"), float("nan")
    m = float(np.mean(ics))
    s = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
    return m, (m / s if s > 1e-12 else 0.0)


def _train_predict(train_df, valid_df, params):
    import lightgbm as lgb
    cols = lgb_model.dropna_cols(train_df)
    # regime 特征在分 regime 训练时不作为输入（组内恒定无信息）
    cols = [c for c in cols if c != "f_mkt_regime"]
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
    return model.predict(vx)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-symbols", type=int, default=300)
    ap.add_argument("--n-estimators", type=int, default=600)
    args = ap.parse_args()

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

    market_state = build_market_state(index_bars, bars_by_symbol=bars_by_symbol)
    features = compute_features_bulk(bars_by_symbol, fund_by_symbol, "reg",
                                     index_bars=index_bars,
                                     market_state_by_date=market_state)
    labeled = make_labels(features, bars_by_symbol, H, cfg["ml"]["label_threshold"])
    labeled = labeled[labeled["ret_fwd_excess"].notna()].reset_index(drop=True)

    # regime 分桶统计
    reg = labeled["f_mkt_regime"]
    print(f"regime 分布：牛 {int((reg==1).sum())} / 震荡 {int((reg==0).sum())} / 熊 {int((reg==-1).sum())} 行")
    print(f"（{time.time()-t0:.0f}s）")

    dates = sorted(labeled["date"].unique())
    cut = int(len(dates) * 0.8)
    train_dates = set(dates[:max(cut - H, 1)])
    valid_dates = set(dates[cut + H:])
    train_df = labeled[labeled["date"].isin(train_dates)]
    valid_df = labeled[labeled["date"].isin(valid_dates)]

    params = dict(cfg["ml"]["lgb_params"])
    params["n_estimators"] = args.n_estimators

    print(f"\n{'实验':<24}{'验证IC':>9}{'ICIR':>8}")
    print("-" * 44)

    # 基线：单模型（regime 作为特征，现状）
    pred = _train_predict(train_df, valid_df, params)
    vdf = valid_df[["date", "ret_fwd_excess"]].copy()
    vdf["pred"] = pred
    ic, icir = _daily_ic(vdf.dropna(), "pred", "ret_fwd_excess")
    print(f"单模型（现状，regime=特征）{ic:>8.4f}{icir:>8.3f}")

    # 分 regime：每个 regime 单独训练+预测，IC 按 regime 内汇总
    reg_names = {1: "牛", 0: "震荡", -1: "熊"}
    per_regime_ic = []
    for r in (1, 0, -1):
        tr = train_df[train_df["f_mkt_regime"] == r]
        va = valid_df[valid_df["f_mkt_regime"] == r]
        if len(tr) < 5000 or len(va) < 5000:
            print(f"分regime {reg_names[r]}：样本不足（训练{len(tr)}/验证{len(va)}），跳过")
            continue
        pred_r = _train_predict(tr, va, params)
        vdf_r = va[["date", "ret_fwd_excess"]].copy()
        vdf_r["pred"] = pred_r
        ic_r, icir_r = _daily_ic(vdf_r.dropna(), "pred", "ret_fwd_excess")
        per_regime_ic.append(ic_r)
        print(f"分regime {reg_names[r]:<8}{ic_r:>15.4f}{icir_r:>8.3f}")

    # 加权平均（按各 regime 验证样本量）
    if per_regime_ic:
        avg = float(np.mean(per_regime_ic))
        print(f"分regime 加权平均{avg:>15.4f}")

    print(f"\n总耗时 {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
