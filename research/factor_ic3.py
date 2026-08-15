"""第三批因子：系统性扩充候选池（约 40 个，学术因子族）。

策略说明：堆因子已验证会共线性稀释（IC 不升反降），本批目标是**扩大候选池
做单因子 IC 初筛**，再配合 research/eval_forward_sel.py 前向选择挑出独立贡献
的少数因子。已落地 amihud_5/mom_20_5，本批聚焦此前未覆盖的维度：
  反转（短期/中期）、收益偏度（彩票）、价格路径（52周高低）、
  流动性（换手率族）、波动率均值回归、量价相关性。

因子设计参照学术思路（De Bondt-Thaler 反转、George-Hwang 52周高点、
Jegadeesh 短期反转、Amihud illiquidity 变体等），用项目数据独立实现。

运行：python research/factor_ic3.py [--start 2024-01-01] [--max-symbols 800]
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


def _c(b): return b["close"].astype(float)
def _ret(c, n=1): return c.pct_change(n)
def _amt(b): return pd.to_numeric(b.get("amount"), errors="coerce")
def _vol(b): return pd.to_numeric(b.get("volume"), errors="coerce")


# ---- 短期反转（De Bondt-Thaler / Jegadeesh）----
def f_rev_1(b): return -_ret(_c(b), 1)          # 昨日反转
def f_rev_3(b): return -_ret(_c(b), 3)
def f_rev_10(b): return -_ret(_c(b), 10)
def f_rev_20(b): return -_ret(_c(b), 20)
def f_rev_60(b): return -_ret(_c(b), 60)        # 中期反转

# ---- 52周高低（George-Hwang）----
def f_52w_high(b):
    c = _c(b)
    h52 = c.rolling(250, min_periods=120).max()
    return c / h52 - 1

def f_52w_low(b):
    c = _c(b)
    l52 = c.rolling(250, min_periods=120).min()
    return c / l52 - 1

# ---- 收益偏度/彩票（Bali 彩票偏好）----
def f_skew_120(b): return _ret(_c(b), 1).rolling(120, min_periods=60).skew()
def f_max_ret_20(b): return _ret(_c(b), 1).rolling(20).max()
def f_max_ret_60(b): return _ret(_c(b), 1).rolling(60).max()
def f_idiosyncratic(b):  # 简化特应波动（减市场，市场代理=个股横截面均值）
    r = _ret(_c(b), 1)
    return r  # 占位，实际在 factor_ic2 已实现

# ---- 换手率族（流动性；用 volume/shares 的代理：amount/price 近似）----
def f_turnover_proxy(b):
    """换手率代理 = amount / (close * 流通股本近似)；无股本数据，用 amount/close 近似。"""
    amt = _amt(b)
    c = _c(b)
    return amt / c.replace(0, np.nan)

def f_turnover_mom(b):
    tp = f_turnover_proxy(b)
    return tp.pct_change(5)

def f_turnover_z60(b):
    tp = f_turnover_proxy(b)
    return (tp - tp.rolling(60).mean()) / tp.rolling(60).std().replace(0, np.nan)

# ---- 波动率均值回归（Ang 低波动 + 波动聚类）----
def f_vol_mean_reversion(b):
    v20 = _ret(_c(b), 1).rolling(20).std()
    v60 = _ret(_c(b), 1).rolling(60).std()
    return v20 - v60

def f_vol_shock(b):
    """波动冲击：当日|收益| vs 20日均值。"""
    r = _ret(_c(b), 1)
    return r.abs() / r.abs().rolling(20).mean().replace(0, np.nan)

def f_realized_vol_ratio(b):
    """已实现波动率 vs 隐含代理（高低价幅度）。"""
    c = _c(b)
    h = b["high"].astype(float)
    l = b["low"].astype(float)
    parkinson = np.sqrt((np.log(h / l) ** 2).rolling(20).mean() / (4 * np.log(2)))
    rv = _ret(c, 1).rolling(20).std()
    return rv / parkinson.replace(0, np.nan)

# ---- 量价相关性（量价背离）----
def f_volprice_corr_60(b):
    c = _c(b)
    v = _vol(b)
    return c.rolling(60).corr(v)

def f_amount_price_corr(b):
    c = _c(b)
    amt = _amt(b)
    return c.rolling(60).corr(amt)

# ---- 价格形态/技术（补齐未覆盖）----
def f_doji(b):
    """十字星：实体占比。"""
    o = b["open"].astype(float)
    c = _c(b)
    h = b["high"].astype(float)
    l = b["low"].astype(float)
    body = (c - o).abs()
    rng = (h - l).replace(0, np.nan)
    return body / rng

def f_upper_shadow(b):
    o = b["open"].astype(float)
    c = _c(b)
    h = b["high"].astype(float)
    l = b["low"].astype(float)
    return (h - np.maximum(o, c)) / (h - l).replace(0, np.nan)

def f_lower_shadow(b):
    o = b["open"].astype(float)
    c = _c(b)
    h = b["high"].astype(float)
    l = b["low"].astype(float)
    return (np.minimum(o, c) - l) / (h - l).replace(0, np.nan)

def f_gap_momentum(b):
    """缺口动量：5日累计缺口。"""
    o = b["open"].astype(float)
    c = _c(b)
    gap = o / c.shift(1) - 1
    return (1 + gap).rolling(5).apply(np.prod, raw=True) - 1

# ---- 量能趋势 ----
def f_amount_trend(b):
    amt = _amt(b)
    return amt / amt.rolling(120).mean() - 1

def f_volume_trend(b):
    v = _vol(b)
    return v / v.rolling(120).mean() - 1

# ---- 价格加速度/高阶 ----
def f_ret_accel_20(b):
    c = _c(b)
    return (c / c.shift(10) - 1) - (c / c.shift(20) - 1)

def f_ret_curve(b):
    """收益曲线：短期 vs 长期动量斜率。"""
    c = _c(b)
    return (c / c.shift(5) - 1) + (c / c.shift(20) - 1) - 2 * (c / c.shift(60) - 1)


FACTORS = {
    "rev_1": f_rev_1, "rev_3": f_rev_3, "rev_10": f_rev_10,
    "rev_20": f_rev_20, "rev_60": f_rev_60,
    "f_52w_high": f_52w_high, "f_52w_low": f_52w_low,
    "skew_120": f_skew_120, "max_ret_20": f_max_ret_20, "max_ret_60": f_max_ret_60,
    "turnover_proxy": f_turnover_proxy, "turnover_mom": f_turnover_mom,
    "turnover_z60": f_turnover_z60,
    "vol_mean_reversion": f_vol_mean_reversion, "vol_shock": f_vol_shock,
    "realized_vol_ratio": f_realized_vol_ratio,
    "volprice_corr_60": f_volprice_corr_60, "amount_price_corr": f_amount_price_corr,
    "doji": f_doji, "upper_shadow": f_upper_shadow, "lower_shadow": f_lower_shadow,
    "gap_momentum": f_gap_momentum,
    "amount_trend": f_amount_trend, "volume_trend": f_volume_trend,
    "ret_accel_20": f_ret_accel_20, "ret_curve": f_ret_curve,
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
    print(f"加载 {len(bars_by_symbol)} 只（{time.time()-t0:.0f}s）")

    recs: dict[str, dict] = {}
    for sym, b in bars_by_symbol.items():
        ret_fwd = forward_returns(b, H)
        d = b["trade_date"].dt.strftime("%Y-%m-%d")
        for name, fn in FACTORS.items():
            try:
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
