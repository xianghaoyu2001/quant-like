"""单因子横截面 IC 评估 harness（真实数据，防未来函数）。

对每个候选因子，计算其逐日横截面 rank IC（因子值 vs 未来 h 日前向收益），
汇总：IC 均值 / ICIR / 正 IC 占比 / 样本日数。用于快速筛选新因子，
只有通过 IC 门槛的因子才值得进入特征管线重训验证。

前向收益口径与生产 aiq.ml.labels.forward_returns 完全一致：
    ret_fwd[T] = close[T+1+h] / open[T+1] - 1   （T 收盘信号 → T+1 开盘入场 → T+1+h 收盘出场）
因子只使用 <=T 的历史数据（rolling/pct_change 天然 as-of，无未来函数）。

运行：python research/factor_ic.py（新因子批次直接扩展 FACTORS 字典——原 factor_ic2/ic3 批次快照已并入 git 历史） [--start 2024-01-01] [--min-days 400]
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

H = 5  # 与 config.ml.label_h 一致


# ---------------------------------------------------------------------------
# 因子注册表：每个因子是一个 (name, fn)。fn(bars) -> pd.Series（对齐 trade_date）。
# bars 是单只股票的日线 DataFrame（已按 trade_date 升序，含 open/high/low/close/volume/amount）。
# 全部只用历史数据（shift/rolling），严禁引用未来（除标签外）。
# ---------------------------------------------------------------------------

def _ret(close: pd.Series, n: int) -> pd.Series:
    return close.pct_change(n)


def _amt(bars: pd.DataFrame) -> pd.Series:
    return pd.to_numeric(bars.get("amount"), errors="coerce")


def _vol(bars: pd.DataFrame) -> pd.Series:
    return pd.to_numeric(bars.get("volume"), errors="coerce")


def f_amihud(bars):
    """Amihud 非流动性：|日收益| / 成交额（成交额越小，单位冲击的价格影响越大）。"""
    amt = _amt(bars).replace(0, np.nan)
    r = _ret(bars["close"].astype(float), 1)
    return (r.abs() / amt) * 1e8


def f_amihud_5(bars):
    """5 日平滑 Amihud 非流动性（对数均值，降噪）。"""
    amt = _amt(bars).replace(0, np.nan)
    r = _ret(bars["close"].astype(float), 1)
    daily = (r.abs() / amt) * 1e8
    return np.log1p(daily.rolling(5).mean())


def f_overnight(bars):
    """隔夜收益：open / prev_close - 1（盘后信息含量）。"""
    c = bars["close"].astype(float)
    o = bars["open"].astype(float)
    return o / c.shift(1) - 1


def f_intraday(bars):
    """日内收益：close / open - 1（盘中动量）。"""
    c = bars["close"].astype(float)
    o = bars["open"].astype(float)
    return c / o - 1


def f_overnight_5(bars):
    """5 日隔夜收益累计（连续跳空方向）。"""
    o = bars["open"].astype(float)
    c = bars["close"].astype(float)
    on = o / c.shift(1) - 1
    return (1 + on).rolling(5).apply(np.prod, raw=True) - 1


def f_amount_mom_5(bars):
    """成交额 5 日动量（量能趋势——放量方向）。"""
    amt = _amt(bars)
    return amt.pct_change(5)


def f_amount_ratio_20(bars):
    """成交额 20 日量比（当日 / 前 20 日均额——量能异常，金额口径比手数更抗拆股）。"""
    amt = _amt(bars)
    return amt / amt.rolling(20).mean()


def f_amount_z60(bars):
    """成交额 60 日 z-score（量能相对自身历史的偏离）。"""
    amt = _amt(bars)
    return (amt - amt.rolling(60).mean()) / amt.rolling(60).std().replace(0, np.nan)


def f_vol_asym_20(bars):
    """波动率不对称：上行半方差 / 下行半方差（上涨动能 vs 下跌风险）。"""
    r = _ret(bars["close"].astype(float), 1)
    up = r.clip(lower=0).rolling(20).std()
    dn = (-r.clip(upper=0)).rolling(20).std()
    return up / dn.replace(0, np.nan)


def f_range_pct(bars):
    """日内振幅：(high-low)/prev_close（波动烈度）。"""
    h = bars["high"].astype(float)
    l = bars["low"].astype(float)
    pc = bars["close"].astype(float).shift(1)
    return (h - l) / pc.replace(0, np.nan)


def f_close_loc(bars):
    """收盘位置：(close-low)/(high-low)——收盘在当日区间的位置（尾盘强势）。"""
    h = bars["high"].astype(float)
    l = bars["low"].astype(float)
    c = bars["close"].astype(float)
    return (c - l) / (h - l).replace(0, np.nan)


def f_vol_to_amount(bars):
    """每手价格代理：amount/volume（成交均价，近似股价水平/市值等级）。"""
    amt = _amt(bars)
    v = _vol(bars).replace(0, np.nan)
    return amt / v


def f_vol_to_amount_z60(bars):
    """成交均价 60 日 z-score（价格中枢漂移的标准化，替代缺失的市值）。"""
    vta = f_vol_to_amount(bars)
    return (vta - vta.rolling(60).mean()) / vta.rolling(60).std().replace(0, np.nan)


def f_streak(bars):
    """连续涨跌天数（+为连涨，-为连跌）——趋势延续信号。"""
    r = _ret(bars["close"].astype(float), 1)
    sign = np.sign(r.fillna(0))
    streak = np.zeros(len(bars))
    run = 0
    s = sign.to_numpy()
    for i in range(len(s)):
        if s[i] > 0:
            run = run + 1 if run > 0 else 1
        elif s[i] < 0:
            run = run - 1 if run < 0 else -1
        else:
            run = 0
        streak[i] = run
    return pd.Series(streak, index=bars.index)


def f_ret_20(bars):
    """20 日动量（基准对照——现有因子，sanity check）。"""
    return _ret(bars["close"].astype(float), 20)


def f_vol_ratio_5(bars):
    """5 日量比（现有因子，sanity check）。"""
    v = _vol(bars)
    return v / v.rolling(5).mean().shift(1)


FACTORS = {
    "amihud": f_amihud,
    "amihud_5": f_amihud_5,
    "overnight": f_overnight,
    "intraday": f_intraday,
    "overnight_5": f_overnight_5,
    "amount_mom_5": f_amount_mom_5,
    "amount_ratio_20": f_amount_ratio_20,
    "amount_z60": f_amount_z60,
    "vol_asym_20": f_vol_asym_20,
    "range_pct": f_range_pct,
    "close_loc": f_close_loc,
    "vol_to_amount": f_vol_to_amount,
    "vol_to_amount_z60": f_vol_to_amount_z60,
    "streak": f_streak,
    "ret_20": f_ret_20,          # 基准
    "vol_ratio_5": f_vol_ratio_5,  # 基准
}


def load_bars(store: SqliteStore, dv: str, start: str, min_days: int) -> dict[str, pd.DataFrame]:
    """加载 start 之后、>=min_days 根日线的股票（全历史供 rolling 窗口预热）。"""
    symbols = [r["symbol"] for r in store.query(
        "SELECT symbol FROM daily_bar WHERE data_version=? AND trade_date>=? "
        "GROUP BY symbol HAVING COUNT(*)>=?", (dv, start, min_days))]
    bars_by_symbol: dict[str, pd.DataFrame] = {}
    raw = store.load_bars_many(symbols, dv)
    for sym, rows in raw.items():
        df = pd.DataFrame(rows)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df.sort_values("trade_date").reset_index(drop=True)
        bars_by_symbol[sym] = df
    return bars_by_symbol


def forward_returns(bars: pd.DataFrame, h: int) -> pd.Series:
    """生产口径前向收益：ret[T] = close[T+1+h]/open[T+1] - 1。"""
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
    ap.add_argument("--max-symbols", type=int, default=0, help="0=全部")
    ap.add_argument("--end", default="")
    args = ap.parse_args()

    cfg = load_config()
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = registry.current_data_version()

    t0 = time.time()
    bars_by_symbol = load_bars(store, dv, args.start, args.min_days)
    if args.max_symbols > 0:
        keys = sorted(bars_by_symbol)[:args.max_symbols]
        bars_by_symbol = {k: bars_by_symbol[k] for k in keys}
    print(f"加载 {len(bars_by_symbol)} 只股票（start>={args.start}, min_days>={args.min_days}）"
          f"，耗时 {time.time()-t0:.0f}s")

    # 逐只算因子 + 标签，堆成一张长表（symbol, date, factor, ret_fwd）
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
            if name not in recs:
                recs[name] = []
            recs[name].append(sub)

    if args.end:
        for name in recs:
            recs[name] = [s[s["date"] <= args.end] for s in recs[name]]

    print(f"\n{'因子':<22}{'IC均值':>8}{'ICIR':>8}{'正IC占比':>9}{'日数':>6}{'样本数':>9}")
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
        ic_mean = float(np.mean(ics))
        ic_std = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
        icir = ic_mean / ic_std if ic_std > 1e-12 else 0.0
        pos = float(np.mean([1 if v > 0 else 0 for v in ics]))
        results.append((name, ic_mean, icir, pos, len(ics), len(df)))

    results.sort(key=lambda r: (-abs(r[1]) if not np.isnan(r[1]) else -1))
    for name, ic, icir, pos, ndays, n in results:
        print(f"{name:<22}{ic:>8.4f}{icir:>8.3f}{pos:>9.2f}{ndays:>6}{n:>9}")

    print(f"\n总耗时 {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
