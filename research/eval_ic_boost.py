"""IC 提升验证：行业中性标签 × 大票池收窄（算法层面，非堆因子）。

已证明堆因子会遇到共线性稀释（IC 0.0597→0.0741 后再加因子不升反降）。
本脚本验证两个更本质的算法方向：
  A. 行业中性标签：A 股行业轮动极强，ret_fwd_excess（减全市场均值）仍含
     大量行业 beta；改用/叠加"减同行业均值"聚焦纯选股 alpha。
  B. 大票池收窄：历史注释实证"800 只大票 valid IC +0.056 vs 全量 cv IC≈0"，
     小票噪声稀释信号；用 amount（成交额，流动性代理）收窄训练池。

运行：python research/eval_ic_boost.py [--max-symbols 400] [--n-estimators 600]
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
from aiq.data.industry import load_industry_map  # noqa: E402
from aiq.features.pipeline import compute_features_bulk  # noqa: E402
from aiq.ml import lgb_model, registry  # noqa: E402
from aiq.ml.labels import make_labels  # noqa: E402

H = 5


def _daily_ic(df, pred_col, tgt_col):
    ics = []
    for _, g in df.groupby("date"):
        if len(g) < 20:
            continue
        ic, _ = spearmanr(g[pred_col], g[tgt_col])
        if not np.isnan(ic):
            ics.append(ic)
    if not ics:
        return float("nan"), float("nan")
    m = float(np.mean(ics))
    s = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
    return m, (m / s if s > 1e-12 else 0.0)


def _train_eval(train_df, valid_df, params, target_col):
    import lightgbm as lgb
    cols = lgb_model.dropna_cols(train_df)
    tx = train_df[cols].astype("float32")
    vx = valid_df[cols].astype("float32")
    fillers = {c: float(tx[c].mean()) for c in cols if tx[c].isna().any()}
    for c, fv in fillers.items():
        tx[c] = tx[c].fillna(fv)
        vx[c] = vx[c].fillna(fv)
    yt = train_df[target_col].astype(float)
    yv = valid_df[target_col].astype(float)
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
    return _daily_ic(vdf, "pred", "tgt")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-symbols", type=int, default=400)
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

    industry_map = load_industry_map(store)
    print(f"行业映射 {len(industry_map)} 只")

    features = compute_features_bulk(bars_by_symbol, fund_by_symbol, "icb",
                                     index_bars=index_bars,
                                     industry_map=industry_map)
    # 加 industry 列 + 每只股票的流动性代理（amount 中位数）
    features["industry"] = features["symbol"].astype(str).map(industry_map).fillna("未知")
    amt_med = {}
    for sym, b in bars_by_symbol.items():
        a = pd.to_numeric(b.get("amount"), errors="coerce")
        amt_med[sym] = float(a.median()) if a.notna().any() else 0.0
    features["_amt_med"] = features["symbol"].astype(str).map(amt_med)

    labeled = make_labels(features, bars_by_symbol, H, cfg["ml"]["label_threshold"])
    labeled = labeled[labeled["ret_fwd"].notna()].reset_index(drop=True)
    # 行业中性标签：ret_fwd 减同日同行业均值（聚焦纯选股 alpha）
    labeled["ret_fwd_ind_neutral"] = (
        labeled["ret_fwd"] - labeled.groupby(["date", "industry"])["ret_fwd"].transform("mean"))
    # 双重中性：市场中性后再减行业均值
    labeled["ret_fwd_excess_ind"] = (
        labeled["ret_fwd_excess"] - labeled.groupby(["date", "industry"])["ret_fwd_excess"].transform("mean"))

    dates = sorted(labeled["date"].unique())
    cut = int(len(dates) * 0.8)
    train_dates = set(dates[:max(cut - H, 1)])
    valid_dates = set(dates[cut + H:])

    # 大票池阈值：全池 amount 中位数（前 50%）
    amt_thresh = float(labeled["_amt_med"].median())
    big_mask = labeled["_amt_med"] >= amt_thresh

    params = dict(cfg["ml"]["lgb_params"])
    params["n_estimators"] = args.n_estimators
    print(f"数据就绪 {time.time()-t0:.0f}s（全池 {len(labeled)} 行，大票池 {int(big_mask.sum())} 行）")

    # 实验矩阵
    experiments = [
        ("市场中性(现状) 全池", "ret_fwd_excess", False),
        ("行业中性 全池", "ret_fwd_ind_neutral", False),
        ("双重中性 全池", "ret_fwd_excess_ind", False),
        ("市场中性 大票池", "ret_fwd_excess", True),
        ("行业中性 大票池", "ret_fwd_ind_neutral", True),
        ("双重中性 大票池", "ret_fwd_excess_ind", True),
    ]
    print(f"\n{'实验':<24}{'验证IC':>9}{'ICIR':>8}")
    print("-" * 44)
    for name, tgt, use_big in experiments:
        sub = labeled[big_mask] if use_big else labeled
        if len(sub) < 10000:
            print(f"{name:<24}{'样本不足':>9}")
            continue
        tr = sub[sub["date"].isin(train_dates)]
        va = sub[sub["date"].isin(valid_dates)]
        if len(tr) < 10000 or len(va) < 10000:
            print(f"{name:<24}{'切分样本不足':>9}")
            continue
        ic, icir = _train_eval(tr, va, params, tgt)
        print(f"{name:<24}{ic:>9.4f}{icir:>8.3f}")

    print(f"\n总耗时 {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
