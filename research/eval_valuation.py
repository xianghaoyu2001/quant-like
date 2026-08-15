"""估值因子验证：baostock 逐日 pe/pb 填补后，IC 是否提升。

fundamental 表 pe/pb/market_cap 历史全 NULL（数据源没给），估值维度完全缺失。
baostock 免费提供逐日 peTTM/pbMRQ/psTTM/换手率，本脚本：
  1. 抓取 --max-symbols 只股票的逐日估值（约 1 秒/只）
  2. 构造 f_pe_ttm/f_pb_mrq/f_ps_ttm/f_turnover 特征（按 trade_date 对齐，as-of 正确）
  3. 单因子 IC + 模型级增量对比（基线 vs +估值特征）

运行：python research/eval_valuation.py [--max-symbols 200] [--n-estimators 600]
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
from aiq.data.baostock_client import fetch_valuation  # noqa: E402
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


def _train_eval(train_df, valid_df, params, extra_cols):
    import lightgbm as lgb
    base_cols = [c for c in lgb_model.dropna_cols(train_df)
                 if c not in ("f_pe_ttm", "f_pb_mrq", "f_ps_ttm", "f_turnover")]
    cols = base_cols + [c for c in extra_cols if c in train_df.columns]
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
    return _daily_ic(vdf, "pred", "tgt")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-symbols", type=int, default=200)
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

    features = compute_features_bulk(bars_by_symbol, fund_by_symbol, "val",
                                     index_bars=index_bars)
    print(f"特征 {len(features)} 行（{time.time()-t0:.0f}s），抓取 {len(bars_by_symbol)} 只估值...")

    # 抓逐日估值并 merge（按 symbol+trade_date 对齐，as-of 正确）
    val_parts = []
    for sym in bars_by_symbol:
        try:
            v = fetch_valuation(sym, "2021-07-01", "2026-07-31")
            if not v.empty:
                v["date"] = pd.to_datetime(v["trade_date"]).dt.strftime("%Y-%m-%d")
                v = v.rename(columns={"pe_ttm": "f_pe_ttm", "pb_mrq": "f_pb_mrq",
                                      "ps_ttm": "f_ps_ttm", "turnover_rate": "f_turnover"})
                val_parts.append(v[["symbol", "date", "f_pe_ttm", "f_pb_mrq", "f_ps_ttm", "f_turnover"]])
        except Exception as e:  # noqa: BLE001
            pass
    if not val_parts:
        print("估值抓取失败，退出")
        return 1
    val = pd.concat(val_parts, ignore_index=True)
    print(f"估值 {len(val)} 行，pe 非空 {val['f_pe_ttm'].notna().sum()}，"
          f"pb 非空 {val['f_pb_mrq'].notna().sum()}（{time.time()-t0:.0f}s）")

    features = features.merge(val, on=["symbol", "date"], how="left")
    labeled = make_labels(features, bars_by_symbol, H, cfg["ml"]["label_threshold"])
    labeled = labeled[labeled["ret_fwd_excess"].notna()].reset_index(drop=True)

    # 单因子 IC（pe/pb 价值效应）
    for fname in ("f_pe_ttm", "f_pb_mrq", "f_ps_ttm", "f_turnover"):
        sub = labeled[labeled[fname].notna()].copy()
        sub[fname] = np.log(sub[fname].clip(lower=1e-9))  # log 估值
        ics = []
        for _, g in sub.groupby("date"):
            if len(g) < 20:
                continue
            ic, _ = spearmanr(g[fname], g["ret_fwd_excess"])
            if not np.isnan(ic):
                ics.append(ic)
        if ics:
            m = float(np.mean(ics))
            print(f"  单因子 {fname}(log): IC={m:+.4f}（{len(ics)} 日）")

    dates = sorted(labeled["date"].unique())
    cut = int(len(dates) * 0.8)
    train_df = labeled[labeled["date"].isin(set(dates[:max(cut - H, 1)]))]
    valid_df = labeled[labeled["date"].isin(set(dates[cut + H:]))]

    params = dict(cfg["ml"]["lgb_params"])
    params["n_estimators"] = args.n_estimators

    print(f"\n{'实验':<28}{'验证IC':>9}{'ICIR':>8}")
    print("-" * 44)
    ic0, icir0 = _train_eval(train_df, valid_df, params, [])
    print(f"基线（现状特征）{ic0:>15.4f}{icir0:>8.3f}")
    ic1, icir1 = _train_eval(train_df, valid_df, params,
                             ["f_pe_ttm", "f_pb_mrq", "f_ps_ttm", "f_turnover"])
    print(f"基线 + 估值4因子{ic1:>16.4f}{icir1:>8.3f}")
    ic2, icir2 = _train_eval(train_df, valid_df, params, ["f_pe_ttm", "f_pb_mrq"])
    print(f"基线 + pe/pb 两因子{ic2:>14.4f}{icir2:>8.3f}")

    print(f"\n总耗时 {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
