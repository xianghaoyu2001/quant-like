"""Full audit reproduction of the overfit finding.

Methodology (per finding text): features recomputed via compute_features_bulk
over 2025-11-01..2026-07-31, labeled via make_labels (h=5), scored with saved
ranker lgb_20260801_023626, daily Spearman IC per trading day, stats over the
last 60 and prior 60 labeled trading days. Also cross-model comparison.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import time
sys.path.insert(0, r"C:\Users\Administrator\ai-quant")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from aiq.config import load_config
from aiq.features.pipeline import compute_features_bulk
from aiq.ml import lgb_model
from aiq.ml.labels import make_labels

DB = r"D:\ai-quant-data\aiq.db"
FROM_DATE = "2025-11-01"
TO_DATE = "2026-07-31"
H = 5
THRESH = 0.03
MODELS = {
    "lgb_20260801_023626": r"D:\ai-quant-data\models\lgb_lgb_20260801_023626.joblib",
    "lgb_20260731_230342": r"D:\ai-quant-data\models\lgb_lgb_20260731_230342.joblib",
    "lgb_20260731_224054": r"D:\ai-quant-data\models\lgb_lgb_20260731_224054.joblib",
    "lgb_20260731_191518": r"D:\ai-quant-data\models\lgb_lgb_20260731_191518.joblib",
}

import sqlite3

def main():
    t0 = time.time()
    cfg = load_config()
    c = sqlite3.connect(DB)
    print("loading bars...", flush=True)
    bars = pd.read_sql_query(
        "SELECT symbol, trade_date, open, high, low, close, volume, amount, limit_up, limit_down "
        "FROM daily_bar WHERE data_version='v1' AND trade_date>=? AND trade_date<=? "
        "ORDER BY symbol, trade_date", c, params=(FROM_DATE, TO_DATE))
    bars["trade_date"] = pd.to_datetime(bars["trade_date"])
    print(f"bars loaded: {len(bars)}", flush=True)

    print("loading fundamentals...", flush=True)
    fund = pd.read_sql_query("SELECT * FROM fundamental WHERE data_version='v1'", c)
    fund["announce_date"] = pd.to_datetime(fund["announce_date"])

    idx = bars[bars["symbol"] == "000300"].copy()
    bars_no_idx = bars[bars["symbol"] != "000300"]
    print(f"index bars: {len(idx)}", flush=True)

    bars_by_symbol = {s: g for s, g in bars_no_idx.groupby("symbol", sort=False) if len(g) >= 65}
    fund_by_symbol = {s: g for s, g in fund.groupby("symbol", sort=False)}
    print(f"symbols with >=65 bars: {len(bars_by_symbol)}", flush=True)

    print("building features...", flush=True)
    feat = compute_features_bulk(bars_by_symbol, fund_by_symbol, "audit",
                                 index_bars=idx if len(idx) > 100 else None)
    print(f"feature rows: {len(feat)}", flush=True)

    print("making labels...", flush=True)
    labeled = make_labels(feat, bars_by_symbol, H, THRESH)
    labeled = labeled[labeled["ret_fwd"].notna()].reset_index(drop=True)
    print(f"labeled rows: {len(labeled)}", flush=True)
    dates = sorted(labeled["date"].unique())
    print(f"labeled date range: {dates[0]} .. {dates[-1]} n_dates={len(dates)}", flush=True)

    recent60 = dates[-60:]
    earlier60 = dates[-120:-60]
    print(f"recent60: {recent60[0]}..{recent60[-1]} (n={len(recent60)})", flush=True)
    print(f"earlier60: {earlier60[0]}..{earlier60[-1]} (n={len(earlier60)})", flush=True)

    for name, path in MODELS.items():
        print(f"\n=== model {name} ===", flush=True)
        art = __import__("joblib").load(path)
        score = lgb_model.predict(path, labeled)
        labeled["pred"] = score.values

        def window_stats(win_dates, tag):
            ics, aucs = [], []
            for d in win_dates:
                g = labeled[labeled["date"] == d]
                m = g["pred"].notna() & g["ret_fwd"].notna()
                if m.sum() < 20:
                    continue
                gg = g[m]
                ic = spearmanr(gg["pred"], gg["ret_fwd"]).statistic
                if np.isfinite(ic):
                    ics.append(float(ic))
                mb = gg["y_buy"].notna()
                if mb.sum() > 20 and gg.loc[mb, "y_buy"].nunique() > 1:
                    try:
                        aucs.append(float(roc_auc_score(gg.loc[mb, "y_buy"], gg.loc[mb, "pred"])))
                    except Exception:
                        pass
            ics = np.array(ics)
            mean = ics.mean() if len(ics) else float("nan")
            std = ics.std(ddof=1) if len(ics) > 1 else float("nan")
            icir = mean / std if std == std else float("nan")
            tstat = mean / (std / np.sqrt(len(ics))) if std == std and len(ics) else float("nan")
            print(f"  {tag}: n_days={len(ics)} mean_IC={mean:.4f} median_IC={np.median(ics):.4f} "
                  f"std={std:.4f} ICIR={icir:.3f} pct_pos={(ics>0).mean():.2f} t={tstat:.2f} "
                  f"mean_daily_AUC={np.mean(aucs) if aucs else float('nan'):.4f} (n_auc={len(aucs)})",
                  flush=True)

        window_stats(recent60, "RECENT60")
        window_stats(earlier60, "EARLIER60")

        m_all = labeled["pred"].notna() & labeled["ret_fwd"].notna()
        pooled = spearmanr(labeled.loc[m_all, "pred"], labeled.loc[m_all, "ret_fwd"]).statistic
        print(f"  POOLED IC: {float(pooled):.4f} (n={int(m_all.sum())})", flush=True)
        mb = labeled["y_buy"].notna()
        if mb.sum() > 20 and labeled.loc[mb, "y_buy"].nunique() > 1:
            pauc = roc_auc_score(labeled.loc[mb, "y_buy"], labeled.loc[mb, "pred"])
            print(f"  POOLED AUC(y_buy): {float(pauc):.4f} (n={int(mb.sum())})", flush=True)

    print(f"\ntotal time: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
