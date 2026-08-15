"""第二批单因子 IC 评估：经典量化因子族（扩充因子池）。

在 factor_ic.py 基础上扩充市场依赖因子（beta/特应波动）与更多动量/流动性/
偏度因子。市场代理用全市场等权日收益（无需额外加载 000300）。

因子设计参照业界/学术量化思路（Jegadeesh-Titman 12-1 动量、Lesmond 零收益
流动性、Bali 彩票偏好最大收益、Ang 特应波动等），但用项目数据独立实现，
不照抄任何仓库代码。

运行：python research/factor_ic2.py [--start 2024-01-01] [--max-symbols 800]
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
from aiq.ml import registry  # noqa: E402

H = 5


def _ret(c, n=1):
    return c.pct_change(n)


def _amt(b):
    return pd.to_numeric(b.get("amount"), errors="coerce")


def _vol(b):
    return pd.to_numeric(b.get("volume"), errors="coerce")


# ---- 动量族 ----
def f_ret_3(b): return _ret(b["close"].astype(float), 3)
def f_ret_10(b): return _ret(b["close"].astype(float), 10)
def f_ret_60(b): return _ret(b["close"].astype(float), 60)
def f_ret_120(b): return _ret(b["close"].astype(float), 120)


def f_mom_12_1(b):
    """经典 12-1 动量（Jegadeesh-Titman）：跳过最近 1 月避免短期反转。"""
    c = b["close"].astype(float)
    return c / c.shift(21) - 1  # 20日前的价格到昨天 ≈ 跳过近1月


def f_mom_20_5(b):
    c = b["close"].astype(float)
    return c / c.shift(5) - 1 - (c / c.shift(20) - 1)


def f_wgt_mom(b):
    """加权动量：近端收益权重高（230日，线性衰减）。"""
    c = b["close"].astype(float)
    r = c.pct_change()
    w = np.arange(230, 0, -1, dtype=float)
    w = w / w.sum()
    return r.rolling(230).apply(lambda x: float(np.dot(x, w[:len(x)])), raw=True)


def f_ret_sign_consist(b):
    """收益符号一致性：20日内正收益占比（趋势质量）。"""
    r = _ret(b["close"].astype(float), 1)
    return (r > 0).rolling(20).mean()


# ---- 波动族 ----
def f_vol_5(b): return _ret(b["close"].astype(float), 1).rolling(5).std()
def f_vol_10(b): return _ret(b["close"].astype(float), 1).rolling(10).std()


def f_vol_ratio_5_20(b):
    v5 = _ret(b["close"].astype(float), 1).rolling(5).std()
    v20 = _ret(b["close"].astype(float), 1).rolling(20).std()
    return v5 / v20.replace(0, np.nan)


def f_downside_std(b):
    r = _ret(b["close"].astype(float), 1)
    return (-r.clip(upper=0)).rolling(20).std()


# ---- 市场依赖（用全市场等权收益作为 market proxy）----
def f_beta_60(b, mkt):
    """60日市场 beta：个股收益对市场收益的滚动回归斜率。"""
    r = _ret(b["close"].astype(float), 1)
    m = pd.Series(mkt.reindex(r.index).to_numpy() if len(mkt) == len(r) else mkt)
    def _beta(x):
        if np.std(x) < 1e-9 or len(x) < 30:
            return np.nan
        return float(np.cov(x, m.loc[x.index])[0, 1] / np.var(x))
    # 简化：滚动 beta = cov(r, m)/var(m)
    def _b(win_r, win_m):
        if np.std(win_m) < 1e-9:
            return np.nan
        return float(np.cov(win_r, win_m)[0, 1] / np.var(win_m))
    out = []
    for i in range(len(r)):
        if i < 60:
            out.append(np.nan)
            continue
        out.append(_b(r.iloc[i-59:i+1].to_numpy(), m.iloc[i-59:i+1].to_numpy()))
    return pd.Series(out, index=r.index)


def f_idio_vol_60(b, mkt):
    """60日特应波动：个股收益对市场收益回归残差 std（Ang et al.）。"""
    r = _ret(b["close"].astype(float), 1)
    m = pd.Series(mkt.reindex(r.index).to_numpy() if len(mkt) == len(r) else mkt)
    out = []
    for i in range(len(r)):
        if i < 60:
            out.append(np.nan)
            continue
        wr = r.iloc[i-59:i+1].to_numpy()
        wm = m.iloc[i-59:i+1].to_numpy()
        if np.std(wm) < 1e-9:
            out.append(np.nan)
            continue
        beta = float(np.cov(wr, wm)[0, 1] / np.var(wm))
        resid = wr - beta * wm
        out.append(float(np.std(resid)))
    return pd.Series(out, index=r.index)


# ---- 流动性族 ----
def f_amihud_20(b):
    amt = _amt(b).replace(0, np.nan)
    r = _ret(b["close"].astype(float), 1)
    return ((r.abs() / amt) * 1e8).rolling(20).mean()


def f_zero_ret_days(b):
    """零收益天数（20日窗口，Lesmond 流动性）：零/近零收益占比——流动性差的股票。"""
    r = _ret(b["close"].astype(float), 1)
    return (r.abs() < 0.001).rolling(20).mean()


def f_amount_cv(b):
    """成交额变异系数（20日）：量能稳定性。"""
    amt = _amt(b)
    return amt.rolling(20).std() / amt.rolling(20).mean().replace(0, np.nan)


# ---- 极值/偏度 ----
def f_max_ret_5(b):
    """5日最大单日收益（彩票偏好，Bali et al.）。"""
    r = _ret(b["close"].astype(float), 1)
    return r.rolling(5).max()


def f_min_ret_5(b):
    r = _ret(b["close"].astype(float), 1)
    return r.rolling(5).min()


def f_skew_60(b):
    return _ret(b["close"].astype(float), 1).rolling(60).skew()


def f_kurt_60(b):
    return _ret(b["close"].astype(float), 1).rolling(60).kurt()


# ---- 时间结构 ----
def f_overnight_20(b):
    c = b["close"].astype(float)
    o = b["open"].astype(float)
    on = o / c.shift(1) - 1
    return (1 + on).rolling(20).apply(np.prod, raw=True) - 1


def f_intraday_20(b):
    c = b["close"].astype(float)
    o = b["open"].astype(float)
    idr = c / o - 1
    return (1 + idr).rolling(20).apply(np.prod, raw=True) - 1


# ---- 价格位置/RSI ----
def f_rsi_21(b):
    c = b["close"].astype(float)
    d = c.diff()
    up = d.clip(lower=0).rolling(21).mean()
    dn = (-d.clip(upper=0)).rolling(21).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def f_close_to_ma20(b):
    c = b["close"].astype(float)
    return c / c.rolling(20).mean() - 1


# 因子注册：market 依赖因子在 fn 签名含 mkt 参数
FACTORS = {
    # 动量
    "ret_3": f_ret_3, "ret_10": f_ret_10, "ret_60": f_ret_60, "ret_120": f_ret_120,
    "mom_12_1": f_mom_12_1, "mom_20_5": f_mom_20_5, "wgt_mom": f_wgt_mom,
    "ret_sign_consist": f_ret_sign_consist,
    # 波动
    "vol_5": f_vol_5, "vol_10": f_vol_10, "vol_ratio_5_20": f_vol_ratio_5_20,
    "downside_std": f_downside_std,
    # 流动性
    "amihud_20": f_amihud_20, "zero_ret_days": f_zero_ret_days, "amount_cv": f_amount_cv,
    # 极值/偏度
    "max_ret_5": f_max_ret_5, "min_ret_5": f_min_ret_5,
    "skew_60": f_skew_60, "kurt_60": f_kurt_60,
    # 时间结构
    "overnight_20": f_overnight_20, "intraday_20": f_intraday_20,
    # 价格位置
    "rsi_21": f_rsi_21, "close_to_ma20": f_close_to_ma20,
}


def load_bars(store, dv, start, min_days):
    symbols = [r["symbol"] for r in store.query(
        "SELECT symbol FROM daily_bar WHERE data_version=? AND trade_date>=? "
        "GROUP BY symbol HAVING COUNT(*)>=?", (dv, start, min_days))]
    raw = store.load_bars_many(symbols, dv)
    out = {}
    for sym, rows in raw.items():
        df = pd.DataFrame(rows)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df.sort_values("trade_date").reset_index(drop=True)
        out[sym] = df
    return out


def market_equal_weight(bars_by_symbol: dict) -> pd.Series:
    """全市场等权日收益（market proxy）——按 trade_date 对齐。"""
    allr = {}
    for sym, b in bars_by_symbol.items():
        b = b.copy()
        b["_d"] = b["trade_date"].dt.strftime("%Y-%m-%d")
        b["_r"] = b["close"].astype(float).pct_change()
        allr[sym] = b.set_index("_d")["_r"]
    df = pd.DataFrame(allr)
    return df.mean(axis=1)


def forward_returns(bars: pd.DataFrame, h: int) -> pd.Series:
    c = bars["close"].astype(float).to_numpy()
    o = bars["open"].astype(float).to_numpy()
    n = len(c)
    ret = np.full(n, np.nan)
    if n > h + 1:
        entry = o[1: n - h]
        exit_ = c[1 + h:]
        r = exit_ / entry - 1
        ok = (entry != 0) & (np.abs(entry / c[:n - h - 1] - 1) <= 0.21) & (np.abs(r) <= 1.0)
        ret[:n - h - 1] = np.where(ok, r, np.nan)
    return pd.Series(ret, index=bars.index)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--min-days", type=int, default=400)
    ap.add_argument("--max-symbols", type=int, default=800)
    args = ap.parse_args()

    cfg = load_config()
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = registry.current_data_version()
    t0 = time.time()

    bars_by_symbol = load_bars(store, dv, args.start, args.min_days)
    if args.max_symbols > 0:
        keys = sorted(bars_by_symbol)[:args.max_symbols]
        bars_by_symbol = {k: bars_by_symbol[k] for k in keys}
    print(f"加载 {len(bars_by_symbol)} 只（{time.time()-t0:.0f}s），算市场等权收益...")
    mkt = market_equal_weight(bars_by_symbol)

    recs: dict[str, dict] = {}
    for sym, b in bars_by_symbol.items():
        ret_fwd = forward_returns(b, H)
        d = b["trade_date"].dt.strftime("%Y-%m-%d")
        # 市场依赖因子需要与个股日线对齐的 market 序列
        mkt_aligned = mkt.reindex(d).to_numpy()
        for name, fn in FACTORS.items():
            try:
                if name in ("beta_60", "idio_vol_60"):
                    fv = fn(b, mkt_aligned)
                else:
                    fv = fn(b)
            except Exception:  # noqa: BLE001
                continue
            sub = pd.DataFrame({"date": d, "f": fv.to_numpy(), "r": ret_fwd.to_numpy()})
            sub = sub[(sub["date"] >= args.start) & sub["f"].notna() & sub["r"].notna()]
            sub = sub[np.isfinite(sub["f"]) & np.isfinite(sub["r"])]
            recs.setdefault(name, []).append(sub)

    print(f"\n{'因子':<22}{'IC均值':>8}{'ICIR':>8}{'正IC占比':>9}{'日数':>6}{'样本':>9}")
    print("-" * 64)
    results = []
    for name in FACTORS:
        parts = recs.get(name) or []
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if len(df) < 10000:
            results.append((name, float("nan"), float("nan"), float("nan"), 0, len(df)))
            continue
        ics = []
        for _, g in df.groupby("date"):
            if len(g) < 30:
                continue
            ic, _ = spearmanr(g["f"], g["r"])
            if not np.isnan(ic):
                ics.append(ic)
        if not ics:
            results.append((name, float("nan"), float("nan"), float("nan"), 0, len(df)))
            continue
        m = float(np.mean(ics))
        s = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
        results.append((name, m, m / s if s > 1e-12 else 0.0,
                        float(np.mean([1 if v > 0 else 0 for v in ics])), len(ics), len(df)))

    results.sort(key=lambda r: (-abs(r[1]) if not np.isnan(r[1]) else -1))
    for name, ic, icir, pos, nd, n in results:
        print(f"{name:<22}{ic:>8.4f}{icir:>8.3f}{pos:>9.2f}{nd:>6}{n:>9}")
    print(f"\n总耗时 {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
