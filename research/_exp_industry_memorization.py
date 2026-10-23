# -*- coding: utf-8 -*-
"""实验：f_industry_code 是不是在记忆？高基数类别 + 噪声二值标签的 LightGBM 病理。

对比 4 个配置在**同一份数据、同一测试段**上的表现：
  A 基线（当前生产参数）
  B cat_smooth 加大（10→200）+ min_data_per_group=200：抑制类别记忆
  C max_cat_threshold 收紧（32→8）：限制类别分裂的取值数
  D 直接去掉 f_industry_code

看两件事：① 行业编码 gain 是否下降；② **测试段逐日 IC 是否提升**
（gain 下降但 IC 不变=纯记忆；gain 下降且 IC 上升=真改善）。

注意：用缓存**基础层**特征（85 列）+ 手工补 f_industry_code，缺 25 个上下文列，
所以绝对 IC 低于生产口径；但四个配置同数据同口径，**相对比较有效**。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config
from aiq.data.industry import load_industry_map
from aiq.data.sqlite_store import SqliteStore

H = 20
TEST_DAYS = 100
N_TREES = 300
TRACK = "main"
BOARDS = ("600", "601", "603", "605", "000", "001", "002", "003", "300", "301", "302")

cfg = load_config()
store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
ind_map = load_industry_map(store)

# ---- 特征（缓存基础层） ----
import glob
from aiq.features.pipeline import feature_cache_path
cache = Path(feature_cache_path(cfg["paths"]["data_dir"], "v1"))
if not cache.exists():
    c = sorted(glob.glob(str(Path(cfg["paths"]["data_dir"]) / "cache" / "features_*.pkl")))
    cache = Path(max(c, key=lambda x: Path(x).stat().st_mtime))
print(f"读特征缓存 {cache.name} …")
f = pd.read_pickle(cache)
f["date"] = f["date"].astype(str)
f["symbol"] = f["symbol"].astype(str).str.zfill(6)
f = f[f["symbol"].str[:3].isin(BOARDS)].copy()
all_d = sorted(f["date"].unique())
keep = all_d[-(700 + H):]
f = f[f["date"].isin(keep)].copy()
f["industry"] = f["symbol"].map(ind_map).fillna("未知")
print(f"  本轨 {len(f):,} 行 / {len(keep)} 日 / {f['symbol'].nunique()} 只")

# ---- 前向收益（日线） ----
syms = sorted(f["symbol"].unique())
ph = ",".join("?" * len(syms))
rows = store.query(
    f"SELECT symbol, trade_date, open, close FROM daily_bar WHERE symbol IN ({ph}) "
    f"AND trade_date>=? ORDER BY symbol, trade_date", (*syms, keep[0]))
bdf = pd.DataFrame(rows)
bdf["trade_date"] = pd.to_datetime(bdf["trade_date"])
print(f"  日线 {len(bdf):,} 行")


def fwd(g):
    g = g.sort_values("trade_date")
    o, c = g["open"].astype(float).to_numpy(), g["close"].astype(float).to_numpy()
    n = len(g)
    r = np.full(n, np.nan)
    if n > H + 1:
        e, x = o[1:n - H], c[1 + H:]
        with np.errstate(divide="ignore", invalid="ignore"):
            rr = x / e - 1.0
        ok = (e != 0) & np.isfinite(rr) & (np.abs(rr) <= 1.0)
        r[:n - H - 1] = np.where(ok, rr, np.nan)
    return pd.Series(r, index=g["trade_date"].astype(str).to_numpy())


parts = [fwd(g).rename("ret_fwd").reset_index().assign(symbol=s)
         for s, g in bdf.groupby("symbol")]
fr = pd.concat(parts).rename(columns={"index": "date"})
m = f.merge(fr, on=["date", "symbol"], how="left")
m = m[m["ret_fwd"].notna()].copy()

# ---- 标签：行业去均值 + (日,行业) 中位数二值化（min_group=5，不足回退当日全市场中位数） ----
m["ind_mean"] = m.groupby(["date", "industry"])["ret_fwd"].transform("mean")
m["ret_ind"] = m["ret_fwd"] - m["ind_mean"]
g = m.groupby(["date", "industry"])["ret_ind"]
med = g.transform("median")
cnt = g.transform("size")
day_med = m.groupby("date")["ret_ind"].transform("median")
thr = med.where(cnt >= 5, day_med)
m["y"] = (m["ret_ind"] > thr).astype(int)
print(f"  带标签 {len(m):,} 行  正例率 {m['y'].mean():.3f}  "
      f"回退占比 {(cnt < 5).mean():.1%}")

feat_cols = [c for c in m.columns if c.startswith("f_")]
if "f_industry_code" not in feat_cols:
    m["f_industry_code"] = m["industry"].astype("category").cat.codes.astype("int32")
    feat_cols.append("f_industry_code")
print(f"  特征 {len(feat_cols)} 列（含手工补的 f_industry_code）")

dates = sorted(m["date"].unique())
test_dates = set(dates[-TEST_DAYS:])
train = m[~m["date"].isin(test_dates)]
test = m[m["date"].isin(test_dates)]
print(f"  训练 {len(train):,} 行 / 测试 {len(test):,} 行（{TEST_DAYS} 日）")

BASE = dict(objective="binary", num_leaves=63, learning_rate=0.05, max_depth=6,
            min_child_samples=100, feature_fraction=0.8, bagging_fraction=0.8,
            bagging_freq=1, lambda_l1=10.0, lambda_l2=10.0, n_estimators=N_TREES,
            verbose=-1, seed=42, n_jobs=8)

CONFIGS = {
    "A 基线":          dict(),
    "B cat_smooth=200": dict(cat_smooth=200, min_data_per_group=200),
    "C max_cat_thr=8":  dict(cat_smooth=100, max_cat_threshold=8),
    "D 去掉行业编码":    dict(drop_industry=True),
}


def daily_ic(pred, tgt, dts, min_n=30):
    df = pd.DataFrame({"p": pred, "y": tgt, "d": dts})
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    ics = []
    for _, gg in df.groupby("d"):
        if len(gg) < min_n or gg["p"].std() < 1e-12 or gg["y"].std() < 1e-12:
            continue
        ics.append(gg["p"].corr(gg["y"], method="spearman"))
    s = pd.Series(ics).dropna()
    return (float(s.mean()), float(s.mean() / s.std(ddof=1)) if len(s) > 1 else 0.0,
            len(s))


import lightgbm as lgb

print(f"\n{'配置':<20}{'行业gain%':>10}{'行业排名':>9}{'测试IC':>10}{'ICIR':>8}{'IC日':>6}")
print("-" * 66)
for name, ov in CONFIGS.items():
    ov = dict(ov)
    drop_ind = ov.pop("drop_industry", False)
    cols = [c for c in feat_cols if not (drop_ind and c == "f_industry_code")]
    cat = [c for c in cols if c == "f_industry_code"]
    Xtr, Xte = train[cols].astype("float32"), test[cols].astype("float32")
    if cat:
        for X in (Xtr, Xte):
            X[cat[0]] = X[cat[0]].astype("int32").astype("category")
    p = dict(BASE)
    p.update(ov)
    mdl = lgb.LGBMClassifier(**p)
    mdl.fit(Xtr, train["y"])
    pred = mdl.predict_proba(Xte)[:, 1]
    ic, icir, n = daily_ic(pred, test["ret_ind"], test["date"].to_numpy())
    gain = np.asarray(mdl.booster_.feature_importance(importance_type="gain"))
    gs = pd.Series(gain / max(gain.sum(), 1) * 100.0, index=cols)
    ind_g = float(gs.get("f_industry_code", 0.0))
    ind_r = int((gs > ind_g).sum() + 1) if "f_industry_code" in gs.index else -1
    print(f"{name:<20}{ind_g:>10.2f}{ind_r:>9}{ic:>10.4f}{icir:>8.3f}{n:>6}")
