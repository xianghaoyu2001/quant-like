"""因子完整分析：IC 排序 + 因子间相关性 + 风格/行业暴露度。

单因子 IC 只是第一层筛选。真正决定因子价值的是三件事：
  1. IC 强弱（每日横截面 rank IC）——已有 factor_ic*.py 的初筛
  2. 因子间相关性——高相关因子（|corr|>0.7）提供的是同一信息，共线冗余
     （"全部新因子一起加反而 IC 下降"的根因）
  3. 暴露度——IC 高的因子可能只是风格 beta（小市值/高换手/行业轮动）伪装成 alpha，
     需"风格/行业中性化 IC"对比：中性化后 IC 若大幅衰减，说明 alpha 来自风格暴露，
     会随风格切换失效

本脚本输出：
  A. 单因子 IC/ICIR/正占比（含已落地 amihud_5/mom_20_5 作基准）
  B. 因子相关矩阵（每日横截面 Spearman 相关取均值；标注 |corr|>0.7 冗余对）
  C. 暴露度：对市值(log)/换手率 的横截面秩相关（风格暴露）；行业中性 IC vs 原始 IC

运行：python research/factor_analysis.py [--max-symbols 800] [--start 2024-01-01]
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
from aiq.data.industry import load_industry_map  # noqa: E402
from aiq.ml import registry  # noqa: E402
from research.factor_ic3 import FACTORS, H, _c, _ret, _amt, _vol, load_bars  # noqa: E402


def _amihud_5(b):
    amt = _amt(b).replace(0, np.nan)
    r = _ret(_c(b), 1)
    return np.log1p(((r.abs() / amt) * 1e8).rolling(5).mean())


def _mom_20_5(b):
    c = _c(b)
    return (c / c.shift(5) - 1) - (c / c.shift(20) - 1)


# 加入已落地因子作基准（评估新因子与它们是否冗余）
BASELINE = {"amihud_5": _amihud_5, "mom_20_5": _mom_20_5}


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


def load_style_data(store, dv, symbols: list[str]) -> tuple[pd.DataFrame, dict]:
    """风格代理：流通市值(log) + 换手率（daily_valuation 表）+ 行业。"""
    rows = store.query(
        f"SELECT symbol, trade_date, market_cap, turnover_rate FROM daily_valuation "
        f"WHERE data_version=? AND symbol IN ({','.join('?'*len(symbols))})",
        [dv] + symbols)
    style = pd.DataFrame(rows)
    style["date"] = pd.to_datetime(style["trade_date"]).dt.strftime("%Y-%m-%d")
    style = style[["symbol", "date", "market_cap", "turnover_rate"]]
    industry = load_industry_map(store)
    return style, industry


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--max-symbols", type=int, default=800)
    args = ap.parse_args()

    cfg = load_config()
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = registry.current_data_version()
    t0 = time.time()

    bars_by_symbol = load_bars(store, dv, args.start, 400)
    if args.max_symbols > 0:
        keys = sorted(bars_by_symbol)[:args.max_symbols]
        bars_by_symbol = {k: bars_by_symbol[k] for k in keys}
    print(f"加载 {len(bars_by_symbol)} 只（{time.time()-t0:.0f}s）")

    style, industry = load_style_data(store, dv, list(bars_by_symbol))

    # 计算全部因子 + 标签 + 风格，堆成长表
    parts = []
    for sym, b in bars_by_symbol.items():
        d = b["trade_date"].dt.strftime("%Y-%m-%d")
        sub = pd.DataFrame({"symbol": sym, "date": d,
                            "ret_fwd": forward_returns(b, H).to_numpy()})
        for name, fn in {**BASELINE, **FACTORS}.items():
            try:
                sub[name] = fn(b).to_numpy()
            except Exception:  # noqa: BLE001
                sub[name] = np.nan
        parts.append(sub)
    df = pd.concat(parts, ignore_index=True)
    df["date"] = df["date"].astype(str)
    df = df[(df["date"] >= args.start)].reset_index(drop=True)
    # 风格 merge
    df = df.merge(style, on=["symbol", "date"], how="left")
    df["mc_log"] = np.log(df["market_cap"])
    df["industry"] = df["symbol"].astype(str).map(industry).fillna("未知")
    print(f"长表 {len(df)} 行（{time.time()-t0:.0f}s）")

    all_factors = list(BASELINE) + list(FACTORS)

    # ---- A. 单因子 IC ----
    print(f"\n{'='*72}\nA. 单因子 IC（每日横截面 rank IC）\n{'='*72}")
    print(f"{'因子':<20}{'IC':>8}{'ICIR':>8}{'正占比':>8}{'风格暴露':>12}{'行业中性IC':>12}")
    ic_rec = {}
    for name in all_factors:
        sub = df[[name, "ret_fwd", "date"]].dropna()
        if len(sub) < 10000:
            continue
        ics = []
        for _, g in sub.groupby("date"):
            if len(g) < 30:
                continue
            ic, _ = spearmanr(g[name], g["ret_fwd"])
            if not np.isnan(ic):
                ics.append(ic)
        if not ics:
            continue
        m = float(np.mean(ics))
        s = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
        icir = m / s if s > 1e-12 else 0.0
        pos = float(np.mean([1 if v > 0 else 0 for v in ics]))
        ic_rec[name] = (m, icir, pos)

        # 市值暴露：每日截面秩相关取均值
        mc_exp = _cross_sectional_corr(df, name, "mc_log")
        # 行业中性 IC：按 (date, industry) 减均值后重算
        ind_ic = _neutralized_ic(df, name)

        print(f"{name:<20}{m:>8.4f}{icir:>8.3f}{pos:>8.2f}{mc_exp:>12.3f}{ind_ic:>12.4f}")
    print(f"（风格暴露 = 因子对 log市值 的横截面秩相关；行业中性IC = 减行业均值后 IC）")

    # ---- B. 因子相关矩阵 ----
    print(f"\n{'='*72}\nB. 因子相关矩阵（每日横截面 Spearman 相关，时间均值）\n{'='*72}")
    corr = _factor_corr_matrix(df, all_factors)
    # 打印紧凑矩阵（数值四舍五入）
    cols = [c for c in all_factors if c in corr.columns]
    print(pd.DataFrame(corr.loc[cols, cols]).round(2).to_string())
    # 找冗余对
    redundant = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            v = corr.iloc[i, j]
            if abs(v) > 0.7:
                redundant.append((cols[i], cols[j], round(v, 3)))
    print(f"\n|corr|>0.7 的冗余因子对：")
    if redundant:
        for a, b, v in sorted(redundant, key=lambda x: -abs(x[2])):
            print(f"  {a} × {b}: {v:+.3f}")
    else:
        print("  无（新因子彼此独立，无共线冗余）")

    # ---- C. 风格中性化 IC ----
    print(f"\n{'='*72}\nC. 风格中性化 IC（市值+换手残差化后 IC）——识别风格 beta 伪装 alpha\n{'='*72}")
    print(f"{'因子':<20}{'原始IC':>9}{'市值中性IC':>11}{'市值+换手中性IC':>15}{'判定':>14}")
    for name in all_factors:
        if name not in ic_rec:
            continue
        raw = ic_rec[name][0]
        mc_n = _neutralized_ic(df, name, cols=["mc_log"])
        mc_tr_n = _neutralized_ic(df, name, cols=["mc_log", "turnover_rate"])
        verdict = "独立alpha" if abs(mc_tr_n) > abs(raw) * 0.7 else (
            "风格beta" if abs(mc_tr_n) < abs(raw) * 0.3 else "部分风格")
        print(f"{name:<20}{raw:>9.4f}{mc_n:>11.4f}{mc_tr_n:>15.4f}{verdict:>14}")

    print(f"\n总耗时 {time.time()-t0:.0f}s")
    return 0


def _cross_sectional_corr(df: pd.DataFrame, a: str, b: str) -> float:
    """每日横截面 Spearman 相关取均值（风格暴露）。"""
    sub = df[[a, b, "date"]].dropna()
    if len(sub) < 1000:
        return float("nan")
    vals = []
    for _, g in sub.groupby("date"):
        if len(g) < 30:
            continue
        r, _ = spearmanr(g[a], g[b])
        if not np.isnan(r):
            vals.append(r)
    return float(np.mean(vals)) if vals else float("nan")


def _neutralized_ic(df: pd.DataFrame, factor: str,
                    cols: list[str] | None = None,
                    by: str = "industry") -> float:
    """中性化后 IC：因子先对 cols（风格）做每日截面 OLS 残差（或按 by 减均值），再算 IC。"""
    sub = df[[factor, "ret_fwd", "date"] + (cols or []) + ([by] if by else [])].dropna()
    if len(sub) < 10000:
        return float("nan")
    out = sub.copy()
    if cols:
        # 每日截面 OLS 残差：factor ~ cols
        resid = []
        for _, g in out.groupby("date"):
            if len(g) < 30:
                continue
            X = g[cols].to_numpy(dtype=float)
            X = np.column_stack([np.ones(len(X)), X])
            y = g[factor].to_numpy(dtype=float)
            try:
                beta, *_ = np.linalg.lstsq(X, y, rcond=None)
                resid.append(pd.Series(y - X @ beta, index=g.index))
            except np.linalg.LinAlgError:
                resid.append(pd.Series(y - y.mean(), index=g.index))
        if not resid:
            return float("nan")
        out["_f_resid"] = pd.concat(resid)
        fcol = "_f_resid"
    else:
        out["_f_center"] = out[factor] - out.groupby(["date", by])[factor].transform("mean")
        fcol = "_f_center"
    ics = []
    for _, g in out.dropna(subset=[fcol]).groupby("date"):
        if len(g) < 30:
            continue
        ic, _ = spearmanr(g[fcol], g["ret_fwd"])
        if not np.isnan(ic):
            ics.append(ic)
    return float(np.mean(ics)) if ics else float("nan")


def _factor_corr_matrix(df: pd.DataFrame, factors: list[str]) -> pd.DataFrame:
    """每日横截面因子相关矩阵（Spearman，时间均值）。"""
    sub = df[["date"] + [f for f in factors if f in df.columns]].dropna()
    if len(sub) < 1000:
        return pd.DataFrame(index=factors, columns=factors)
    # 每日因子截面秩（向量化，避免逐对 spearman 慢）
    rank_parts = []
    for _, g in sub.groupby("date"):
        if len(g) < 30:
            continue
        r = g[factors].rank(pct=True)
        r["date"] = g["date"].values
        rank_parts.append(r)
    rank_df = pd.concat(rank_parts, ignore_index=True)
    corr = rank_df.groupby("date")[factors].corr().groupby(level=1).mean()
    return corr


if __name__ == "__main__":
    raise SystemExit(main())
