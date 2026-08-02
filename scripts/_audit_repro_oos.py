"""Audit reproduction: daily rank IC for model lgb_20260801_023626 over window."""
import pathlib
import sys
import time

sys.path.insert(0, r"C:\Users\Administrator\ai-quant")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore
from aiq.features.pipeline import compute_features_bulk
from aiq.ml.lgb_model import predict as model_predict
from aiq.ml.labels import make_labels

WINDOW_START = "2025-11-01"
WINDOW_END = "2026-07-31"
H = 5
THRESH = 0.03
MODEL_VERSION = "lgb_20260801_023626"

def main():
    t0 = time.time()
    cfg = load_config()
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = "v1"

    # All symbols with >=1 bar in window
    sym_rows = store.query(
        "SELECT DISTINCT symbol FROM daily_bar WHERE data_version=? AND trade_date>=? AND trade_date<=?",
        (dv, WINDOW_START, WINDOW_END))
    symbols = [r["symbol"] for r in sym_rows]
    print(f"symbols in window: {len(symbols)}", flush=True)

    # Load bars per symbol (window only)
    bars_by_symbol = {}
    for sym in symbols:
        rows = store.load_bars(sym, dv, start=WINDOW_START, end=WINDOW_END)
        if len(rows) < 65:
            continue
        df = pd.DataFrame(rows)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        bars_by_symbol[sym] = df.sort_values("trade_date").reset_index(drop=True)
    print(f"symbols with >=65 bars in window: {len(bars_by_symbol)}", flush=True)

    # Fundamentals
    fund_by_symbol = {}
    for sym in symbols:
        f = pd.DataFrame(store.query(
            "SELECT * FROM fundamental WHERE symbol=? AND data_version=?", (sym, dv)))
        if not f.empty:
            fund_by_symbol[sym] = f
    print(f"symbols with fundamentals: {len(fund_by_symbol)}", flush=True)

    # Index bars (full history for relative-return lookback)
    idx_rows = store.load_bars("000300", dv)
    index_bars = pd.DataFrame(idx_rows) if len(idx_rows) > 100 else None
    if index_bars is not None:
        index_bars["trade_date"] = pd.to_datetime(index_bars["trade_date"])
    print(f"index bars: {0 if index_bars is None else len(index_bars)}", flush=True)

    print("compute features...", flush=True)
    features = compute_features_bulk(bars_by_symbol, fund_by_symbol, "audit", index_bars=index_bars)
    print(f"feature rows: {len(features)}", flush=True)
    if features.empty:
        print("NO FEATURES")
        return
    fdates = sorted(features["date"].unique())
    print(f"feature date range: {fdates[0]} .. {fdates[-1]}", flush=True)

    labeled = make_labels(features, bars_by_symbol, H, THRESH)
    labeled = labeled[labeled["ret_fwd"].notna()].reset_index(drop=True)
    print(f"labeled rows: {len(labeled)}", flush=True)
    ldates = sorted(labeled["date"].unique())
    print(f"labeled date range: {ldates[0]} .. {ldates[-1]}  n_dates={len(ldates)}", flush=True)
    print(f"labeled/symbol rows: {len(labeled)/len(bars_by_symbol):.0f}", flush=True)

    # Predict with saved ranker
    model_path = store.query_one(
        "SELECT path FROM model_registry WHERE model_version=?", (MODEL_VERSION,))["path"]
    print(f"model path: {model_path}", flush=True)
    pred = model_predict(model_path, labeled)
    labeled["pred"] = pred.values

    # Daily IC
    rows_ic = []
    daily_auc = []
    for d, g in labeled.groupby("date"):
        mask = g["pred"].notna() & g["ret_fwd"].notna()
        if mask.sum() < 30:
            continue
        gg = g[mask]
        ic, _ = spearmanr(gg["pred"], gg["ret_fwd"])
        rows_ic.append((str(d), float(ic), int(mask.sum())))
        m = gg["y_buy"].notna()
        if m.sum() > 30 and gg.loc[m, "y_buy"].nunique() > 1:
            try:
                daily_auc.append((str(d), float(roc_auc_score(gg.loc[m, "y_buy"], gg.loc[m, "pred"]))))
            except Exception:
                pass
    ic_df = pd.DataFrame(rows_ic, columns=["date", "ic", "n"])
    print(f"\ndaily IC series: n={len(ic_df)}", flush=True)
    print(ic_df.tail(8).to_string(index=False), flush=True)

    # Define 60-trading-day windows ending at last labeled date
    last_date = max(ic_df["date"])
    all_dates = sorted(ic_df["date"])
    recent = all_dates[-60:]
    earlier = all_dates[-120:-60]
    for name, w in (("RECENT60", recent), ("EARLIER60", earlier)):
        sub = ic_df[ic_df["date"].isin(w)]
        mean_ic = sub["ic"].mean()
        std_ic = sub["ic"].std(ddof=1)
        icir = mean_ic / std_ic if std_ic else float("nan")
        npos = (sub["ic"] > 0).mean()
        tstat = mean_ic / (std_ic / np.sqrt(len(sub))) if std_ic else float("nan")
        print(f"{name}: n_days={len(sub)} mean_IC={mean_ic:.4f} median_IC={sub['ic'].median():.4f} "
              f"std={std_ic:.4f} ICIR={icir:.3f} pct_pos={npos:.2f} t={tstat:.2f} "
              f"range={sub['date'].min()}..{sub['date'].max()}", flush=True)

    # Pooled
    mask = labeled["pred"].notna() & labeled["ret_fwd"].notna()
    pooled_ic, _ = spearmanr(labeled.loc[mask, "pred"], labeled.loc[mask, "ret_fwd"])
    print(f"POOLED IC: {float(pooled_ic):.4f} (n={int(mask.sum())})", flush=True)
    m = labeled["y_buy"].notna()
    if m.sum() > 30 and labeled.loc[m, "y_buy"].nunique() > 1:
        pauc = roc_auc_score(labeled.loc[m, "y_buy"], labeled.loc[m, "pred"])
        print(f"POOLED AUC(y_buy): {float(pauc):.4f} (n={int(m.sum())})", flush=True)
    if daily_auc:
        da = pd.DataFrame(daily_auc, columns=["date", "auc"])
        print(f"MEAN DAILY AUC: {da['auc'].mean():.4f} (n_days={len(da)})", flush=True)

    print(f"total time: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
