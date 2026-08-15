"""算法 A/B 评估：目标函数 × 标签目标 × 新因子增量（真实数据，模型级 OOS IC）。

回答三个"能否变强"的问题：
  1. 目标函数：LightGBM regression(L2) vs huber vs fair（对离群标签更稳健）
  2. 标签目标：ret_fwd_excess（现状）vs ret_fwd_risk_adj（波动率调整）vs ret_fwd（绝对）
  3. 新因子增量：基线特征 vs 基线+新因子（非流动性/量能/隔夜/波动不对称）

方法：子样本（--max-symbols）+ 前 80% 训 / 后 20% 验（边界 purge=h），
复用生产特征管线 compute_features_bulk + make_labels，验证集逐日 rank IC。
新因子只在研究脚本内计算（不落地生产代码），通过后再决定是否入管线。

运行：python research/eval_algo.py [--max-symbols 400] [--n-estimators 800]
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

# 新因子（研究脚本内联，与 factor_ic.py 同口径）


def _amt(b): return pd.to_numeric(b.get("amount"), errors="coerce")


def f_amihud_5(b):
    amt = _amt(b).replace(0, np.nan)
    r = b["close"].astype(float).pct_change(1)
    daily = (r.abs() / amt) * 1e8
    return np.log1p(daily.rolling(5).mean())


def f_amount_ratio_20(b):
    amt = _amt(b)
    return amt / amt.rolling(20).mean()


def f_amount_z60(b):
    amt = _amt(b)
    return (amt - amt.rolling(60).mean()) / amt.rolling(60).std().replace(0, np.nan)


def f_vol_asym_20(b):
    r = b["close"].astype(float).pct_change(1)
    up = r.clip(lower=0).rolling(20).std()
    dn = (-r.clip(upper=0)).rolling(20).std()
    return up / dn.replace(0, np.nan)


def f_overnight(b):
    c = b["close"].astype(float)
    o = b["open"].astype(float)
    return o / c.shift(1) - 1


def f_range_pct(b):
    h = b["high"].astype(float)
    l = b["low"].astype(float)
    pc = b["close"].astype(float).shift(1)
    return (h - l) / pc.replace(0, np.nan)


NEW_FACTORS = {
    "f_amihud_5": f_amihud_5,
    "f_amount_ratio_20": f_amount_ratio_20,
    "f_amount_z60": f_amount_z60,
    "f_vol_asym_20": f_vol_asym_20,
    "f_overnight": f_overnight,
    "f_range_pct": f_range_pct,
}


def add_new_factors(features: pd.DataFrame, bars_by_symbol: dict) -> pd.DataFrame:
    """把新因子按 (symbol, date) join 到特征表（as-of：因子只用 <=T 历史）。"""
    parts = []
    for sym, b in bars_by_symbol.items():
        b = b.sort_values("trade_date").reset_index(drop=True)
        d = b["trade_date"].dt.strftime("%Y-%m-%d")
        sub = pd.DataFrame({"symbol": sym, "date": d})
        for name, fn in NEW_FACTORS.items():
            try:
                sub[name] = fn(b).to_numpy()
            except Exception:  # noqa: BLE001
                sub[name] = np.nan
        parts.append(sub)
    nf = pd.concat(parts, ignore_index=True)
    return features.merge(nf, on=["symbol", "date"], how="left")


def _daily_ic(df: pd.DataFrame, pred_col: str, tgt_col: str) -> tuple[float, float]:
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


def _train_eval(train_df, valid_df, params, tmp_dir, target_col, objective, use_new):
    """训练一个 LGBMRegressor（自定义 objective + target），返回验证 rank IC。"""
    import lightgbm as lgb
    cols = lgb_model.dropna_cols(train_df)
    if not use_new:
        cols = [c for c in cols if c not in NEW_FACTORS]
    tx = train_df[cols].astype("float32")
    vx = valid_df[cols].astype("float32")
    fillers = {c: float(tx[c].mean()) for c in cols if tx[c].isna().any()}
    for c, fv in fillers.items():
        tx[c] = tx[c].fillna(fv)
        vx[c] = vx[c].fillna(fv)
    yt = train_df[target_col].astype(float)
    yv = valid_df[target_col].astype(float)
    # 与生产一致：winsorize ±3σ（训练集统计）
    mu, sd = float(np.nanmean(yt)), float(np.nanstd(yt)) or 1.0
    yt = np.clip(yt, mu - 3 * sd, mu + 3 * sd)
    yv = np.clip(yv, mu - 3 * sd, mu + 3 * sd)
    extra = {k: v for k, v in params.items()
             if k not in ("n_estimators", "objective", "early_stopping_rounds")}
    model = lgb.LGBMRegressor(n_estimators=params["n_estimators"], objective=objective,
                              verbose=-1, early_stopping_rounds=300, **extra)
    model.fit(tx, yt, eval_set=[(vx, yv)])
    pred = model.predict(vx)
    vdf = pd.DataFrame({"date": valid_df["date"], "pred": pred, "tgt": yv}).dropna()
    ic, icir = _daily_ic(vdf, "pred", "tgt")
    return ic, icir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-symbols", type=int, default=400)
    ap.add_argument("--n-estimators", type=int, default=800)
    args = ap.parse_args()

    cfg = load_config()
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = registry.current_data_version()

    t0 = time.time()
    symbols = [r["symbol"] for r in store.query(
        "SELECT symbol FROM daily_bar WHERE data_version=? GROUP BY symbol "
        "HAVING COUNT(*)>900", (dv,))][:args.max_symbols]
    print(f"子样本 {len(symbols)} 只")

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

    print("构建特征表...")
    features = compute_features_bulk(bars_by_symbol, fund_by_symbol, "algo",
                                     index_bars=index_bars)
    print(f"  特征 {len(features)} 行（{time.time()-t0:.0f}s），追加新因子...")
    features = add_new_factors(features, bars_by_symbol)
    labeled = make_labels(features, bars_by_symbol, H, cfg["ml"]["label_threshold"])
    labeled = labeled[labeled["ret_fwd_excess"].notna()].reset_index(drop=True)
    dates = sorted(labeled["date"].unique())
    cut = int(len(dates) * 0.8)
    train_df = labeled[labeled["date"].isin(set(dates[:max(cut - H, 1)]))]
    valid_df = labeled[labeled["date"].isin(set(dates[cut + H:]))]
    print(f"  训练 {len(train_df)} / 验证 {len(valid_df)} 行（{time.time()-t0:.0f}s）")

    params = dict(cfg["ml"]["lgb_params"])
    params["n_estimators"] = args.n_estimators
    tmp_dir = pathlib.Path(cfg["paths"]["data_dir"]) / "models"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'实验':<32}{'验证IC':>9}{'ICIR':>8}")
    print("-" * 52)
    # 实验 1：目标函数（固定 target=ret_fwd_excess，特征=基线）
    for obj in ("regression", "huber", "fair"):
        ic, icir = _train_eval(train_df, valid_df, params, tmp_dir,
                               "ret_fwd_excess", obj, use_new=False)
        print(f"目标函数 {obj:<22}{ic:>9.4f}{icir:>8.3f}")

    # 实验 2：标签目标（固定 objective=regression，特征=基线）
    for tgt in ("ret_fwd_excess", "ret_fwd_risk_adj", "ret_fwd"):
        if tgt not in labeled.columns:
            continue
        ic, icir = _train_eval(train_df, valid_df, params, tmp_dir,
                               tgt, "regression", use_new=False)
        print(f"标签目标 {tgt:<20}{ic:>9.4f}{icir:>8.3f}")

    # 实验 3：新因子增量（固定 objective=regression, target=ret_fwd_excess）
    ic0, icir0 = _train_eval(train_df, valid_df, params, tmp_dir,
                             "ret_fwd_excess", "regression", use_new=False)
    ic1, icir1 = _train_eval(train_df, valid_df, params, tmp_dir,
                             "ret_fwd_excess", "regression", use_new=True)
    print(f"新因子 基线{ic0:>20.4f}{icir0:>8.3f}")
    print(f"新因子 基线+新因子{ic1:>14.4f}{icir1:>8.3f}")

    print(f"\n总耗时 {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
