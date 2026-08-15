"""前向特征选择：贪心找最优新因子组合（避免共线性稀释）。

单因子筛选后，逐个加入验证 IC 提升最大的因子，直到不再提升。
运行：python research/eval_forward_sel.py [--max-symbols 300] [--n-estimators 600]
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


FNS = {
    "f_amihud_5": lambda b: np.log1p(((b["close"].astype(float).pct_change(1).abs()
                                       / _amt(b).replace(0, np.nan)) * 1e8).rolling(5).mean()),
    "f_mom_20_5": lambda b: (b["close"].astype(float) / b["close"].astype(float).shift(5) - 1)
                            - (b["close"].astype(float) / b["close"].astype(float).shift(20) - 1),
    "f_min_ret_5": lambda b: b["close"].astype(float).pct_change(1).rolling(5).min(),
    "f_max_ret_5": lambda b: b["close"].astype(float).pct_change(1).rolling(5).max(),
    "f_zero_ret_days": lambda b: (b["close"].astype(float).pct_change(1).abs() < 0.001).rolling(20).mean(),
    "f_amount_cv": lambda b: _amt(b).rolling(20).std() / _amt(b).rolling(20).mean().replace(0, np.nan),
}


def _train_eval(train_df, valid_df, params, extra_cols):
    import lightgbm as lgb
    cols = [c for c in lgb_model.dropna_cols(train_df) if c not in FNS]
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

    features = compute_features_bulk(bars_by_symbol, fund_by_symbol, "fs",
                                     index_bars=index_bars)
    parts = []
    for sym, b in bars_by_symbol.items():
        b = b.sort_values("trade_date").reset_index(drop=True)
        d = b["trade_date"].dt.strftime("%Y-%m-%d")
        sub = pd.DataFrame({"symbol": sym, "date": d})
        for name, fn in FNS.items():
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
    print(f"数据就绪 {time.time()-t0:.0f}s")

    params = dict(cfg["ml"]["lgb_params"])
    params["n_estimators"] = args.n_estimators

    # 前向选择
    base_ic, base_icir = _train_eval(train_df, valid_df, params, [])
    print(f"\n基线 IC={base_ic:.4f}（ICIR {base_icir:.3f}）")
    print(f"{'步骤':<6}{'加入因子':<16}{'IC':>9}{'ICIR':>8}{'累计因子'}")
    print("-" * 60)
    selected: list[str] = []
    best_ic = base_ic
    candidates = list(FNS.keys())
    for step in range(1, 7):
        best_cand, best_cand_ic = None, best_ic
        for cand in candidates:
            if cand in selected:
                continue
            ic, icir = _train_eval(train_df, valid_df, params, selected + [cand])
            if ic > best_cand_ic:
                best_cand, best_cand_ic = cand, ic
        if best_cand is None or best_cand_ic <= best_ic + 1e-4:
            print(f"停止：无因子再提升（当前 IC={best_ic:.4f}）")
            break
        selected.append(best_cand)
        best_ic = best_cand_ic
        print(f"{step:<6}{best_cand:<16}{best_ic:>9.4f}{'':>8}{','.join(selected)}")
    print(f"\n最优组合：{selected or '（无额外因子）'}，最终 IC={best_ic:.4f}")
    print(f"总耗时 {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
