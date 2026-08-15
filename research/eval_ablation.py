"""新因子消融（ablation）：确认每个新因子族的独立 IC 贡献，避免加冗余因子稀释特征。

复用 eval_algo 的数据管线（一次加载），对因子族做增量训练：
  基线（生产 171 特征）→ +非流动性 → +波动不对称 → +成交额量比 → 全加。
运行：python research/eval_ablation.py [--max-symbols 300] [--n-estimators 600]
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

H = 5


def _amt(b): return pd.to_numeric(b.get("amount"), errors="coerce")


def f_amihud_5(b):
    amt = _amt(b).replace(0, np.nan)
    r = b["close"].astype(float).pct_change(1)
    return np.log1p(((r.abs() / amt) * 1e8).rolling(5).mean())


def f_vol_asym_20(b):
    r = b["close"].astype(float).pct_change(1)
    up = r.clip(lower=0).rolling(20).std()
    dn = (-r.clip(upper=0)).rolling(20).std()
    return up / dn.replace(0, np.nan)


def f_amount_ratio_20(b):
    amt = _amt(b)
    return amt / amt.rolling(20).mean()


# 因子族：只保留真正全新的维度（与 f_amt_z60/f_gap/f_klen 重叠的已剔除）
GROUPS = {
    "非流动性(amihud_5)": {"f_amihud_5": f_amihud_5},
    "波动不对称(vol_asym_20)": {"f_vol_asym_20": f_vol_asym_20},
    "成交额量比(amount_ratio_20)": {"f_amount_ratio_20": f_amount_ratio_20},
}


def _train_eval(train_df, valid_df, params, extra_cols):
    import lightgbm as lgb
    cols = [c for c in lgb_model.dropna_cols(train_df) if not c.startswith("f_amihud")
            and c not in ("f_vol_asym_20", "f_amount_ratio_20")]
    cols = cols + [c for c in extra_cols if c in train_df.columns]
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
    ics = []
    for _, g in vdf.groupby("date"):
        if len(g) < 30:
            continue
        ic, _ = spearmanr(g["pred"], g["tgt"])
        if not np.isnan(ic):
            ics.append(ic)
    m = float(np.mean(ics))
    s = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
    return m, (m / s if s > 1e-12 else 0.0)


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

    features = compute_features_bulk(bars_by_symbol, fund_by_symbol, "abl",
                                     index_bars=index_bars)
    # 追加三个全新因子列
    parts = []
    for sym, b in bars_by_symbol.items():
        b = b.sort_values("trade_date").reset_index(drop=True)
        d = b["trade_date"].dt.strftime("%Y-%m-%d")
        sub = pd.DataFrame({"symbol": sym, "date": d})
        for gname, g in GROUPS.items():
            for name, fn in g.items():
                try:
                    sub[name] = fn(b).to_numpy()
                except Exception:  # noqa: BLE001
                    sub[name] = np.nan
        parts.append(sub)
    features = features.merge(pd.concat(parts, ignore_index=True),
                              on=["symbol", "date"], how="left")
    labeled = make_labels(features, bars_by_symbol, H, cfg["ml"]["label_threshold"])
    labeled = labeled[labeled["ret_fwd_excess"].notna()].reset_index(drop=True)
    dates = sorted(labeled["date"].unique())
    cut = int(len(dates) * 0.8)
    train_df = labeled[labeled["date"].isin(set(dates[:max(cut - H, 1)]))]
    valid_df = labeled[labeled["date"].isin(set(dates[cut + H:]))]
    print(f"数据就绪 {time.time()-t0:.0f}s（训练 {len(train_df)} / 验证 {len(valid_df)}）")

    params = dict(cfg["ml"]["lgb_params"])
    params["n_estimators"] = args.n_estimators

    print(f"\n{'消融配置':<34}{'验证IC':>9}{'ICIR':>8}")
    print("-" * 54)
    all_cols = [c for g in GROUPS.values() for c in g]
    ic0, icir0 = _train_eval(train_df, valid_df, params, [])
    print(f"基线（生产特征）{ic0:>17.4f}{icir0:>8.3f}")
    for gname, g in GROUPS.items():
        cols = list(g.keys())
        ic, icir = _train_eval(train_df, valid_df, params, cols)
        print(f"基线 + {gname:<22}{ic:>9.4f}{icir:>8.3f}")
    ic1, icir1 = _train_eval(train_df, valid_df, params, all_cols)
    print(f"基线 + 全部三个因子族{ic1:>14.4f}{icir1:>8.3f}")

    print(f"\n总耗时 {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
