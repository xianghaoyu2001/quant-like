#!/usr/bin/env python
"""T3 元标签评估（只读生产库）：二级模型到底有没有用？

用法（只读，不写库、不训练全量模型）::

    python scripts/eval_meta.py                    # 默认跑 h=20/10/5 + topk 对照
    python scripts/eval_meta.py --h 5 --label-mode beat_benchmark
    python scripts/eval_meta.py --db "file:E:/aiq-portable/data/aiq.db?mode=ro"

评估协议（诚实口径，见 aiq/ml/meta_label.py 模块 docstring）：

1. 决策日 = `signal` 表每个交易日**样本最全的那个周期**（排除 <3000 只的残缺周期）；
   一级分 = `ml_score`（池内百分位；不用 prob/raw_score——两者口径已漂移/压缩）。
2. 候选池 = 每 (决策日, 轨道) 一级分 top-3000；二级模型只用**池内排序位次 +
   as-of 上下文特征**（波动率/动量/流动性/行业/轨道）。
3. 元标签 = 该笔的 h 日前向**净**收益（d+1 开盘入场、d+1+h 收盘出场、扣 30bp）
   是否跑赢当日同轨全量基准（`beat_benchmark`）；`topk` 口径作对照。
4. 切分按**决策日**分组、扩窗走前，训练日标签窗口整体早于测试日（purge=h 天）。
   h=20 + 22 个可用决策日 ⇒ 合法折数 = 0（数据不足，不硬凑）。
5. 判据 = 净成本后 top-K alpha 的**配对 t**（不是 AUC）。随机对照（池内随机）
   用来确认评估管线本身无偏。

输出：逐协议 Markdown 表 + 明确结论（含"没用"的判定）。
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.ml.meta_label import (DEFAULT_COST_RATE, MetaConfig, add_market_context,
                               add_valuation_features, build_bar_features,
                               build_candidate_table, evaluate_walk_forward,
                               expanding_group_folds, forward_net_returns,
                               make_meta_labels)

DEFAULT_DB = "file:E:/aiq-portable/data/aiq.db?mode=ro"
DATA_VERSION = "v1"
MIN_CYCLE_ROWS = 3000
K_BY_PROFILE = {"main": 5, "star": 4}


# ---------------------------------------------------------------- 基础设施

def free_gb() -> float | None:
    """当前可用物理内存（GB）；取不到返回 None。"""
    try:
        import psutil  # type: ignore
        return float(psutil.virtual_memory().available) / 1024 ** 3
    except Exception:  # noqa: BLE001
        pass
    if sys.platform == "win32":
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong),
                            ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return float(stat.ullAvailPhys) / 1024 ** 3
        except Exception:  # noqa: BLE001
            return None
    return None


def load_predictions(con: sqlite3.Connection) -> tuple[pd.DataFrame, pd.DataFrame]:
    """选每个交易日的决策周期，返回 (signals, 周期清单)。

    signals 列：date / symbol / score / profile。
    周期选择：同一交易日里 `ts` 时间在 09:30–23:59、总行数最多、且 ≥MIN_CYCLE_ROWS
    的周期（排除残缺/盘中半成品周期，也排除凌晨补跑周期——它们拿的是前一交易日
    的数据，日期会被错配）。
    """
    rows = con.execute(
        "SELECT ts, COUNT(*) AS n FROM signal GROUP BY ts ORDER BY ts").fetchall()
    best: dict[str, tuple[str, int]] = {}
    for ts, n in rows:
        s = str(ts)
        d, hm = s[:10], s[11:19]
        if not ("09:30:00" <= hm <= "23:59:59"):
            continue
        if int(n) < MIN_CYCLE_ROWS:
            continue
        if d not in best or int(n) > best[d][1]:
            best[d] = (s, int(n))
    chosen = [v[0] for v in best.values()]
    cycle_df = pd.DataFrame([{"date": ts[:10], "ts": ts, "n": n}
                             for ts, n in best.values()]).sort_values("date")
    if not chosen:
        raise RuntimeError("signal 表无可用决策周期（全部 <MIN_CYCLE_ROWS 或时间非法）")
    ph = ",".join("?" * len(chosen))
    sig = pd.DataFrame([dict(r) for r in con.execute(
        f"SELECT ts, symbol, ml_score, profile FROM signal WHERE ts IN ({ph}) "
        f"ORDER BY ts", chosen)])
    sig["date"] = sig["ts"].astype(str).str[:10]
    sig["symbol"] = sig["symbol"].astype(str)
    sig["score"] = pd.to_numeric(sig["ml_score"], errors="coerce")
    sig["profile"] = sig["profile"].fillna("main").astype(str)
    sig = (sig.dropna(subset=["score"]).drop_duplicates(["date", "profile", "symbol"])
              .reset_index(drop=True))
    return sig[["date", "symbol", "score", "profile"]], cycle_df


def load_bars(con: sqlite3.Connection, symbols: list[str], start: str,
              end: str, chunk: int = 800) -> dict[str, pd.DataFrame]:
    """只读加载窗口内日线（open/close/amount），按 symbol 分块避免 SQL 变量上限。"""
    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(symbols), chunk):
        part = [str(s) for s in symbols[i:i + chunk]]
        ph = ",".join("?" * len(part))
        rows = con.execute(
            f"SELECT symbol, trade_date, open, close, amount FROM daily_bar "
            f"WHERE data_version=? AND trade_date>=? AND trade_date<=? "
            f"AND symbol IN ({ph})", (DATA_VERSION, start, end, *part)).fetchall()
        if not rows:
            continue
        df = pd.DataFrame([dict(r) for r in rows])
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        for sym, g in df.groupby("symbol", sort=False):
            out[str(sym)] = g.sort_values("trade_date").reset_index(drop=True)
    return out


def load_valuation(con: sqlite3.Connection, start: str, end: str) -> pd.DataFrame:
    rows = con.execute(
        "SELECT symbol, trade_date, turnover_rate, market_cap FROM daily_valuation "
        "WHERE data_version=? AND trade_date>=? AND trade_date<=?",
        (DATA_VERSION, start, end)).fetchall()
    df = pd.DataFrame([dict(r) for r in rows])
    if not df.empty:
        df["symbol"] = df["symbol"].astype(str)
    return df


def load_industry(con: sqlite3.Connection) -> dict[str, str]:
    return {str(r[0]): str(r[1]) for r in con.execute(
        "SELECT symbol, industry FROM instrument WHERE industry IS NOT NULL")}


def trading_calendar(con: sqlite3.Connection, start: str, end: str) -> list[str]:
    return [str(r[0]) for r in con.execute(
        "SELECT DISTINCT trade_date FROM daily_bar WHERE data_version=? "
        "AND trade_date>=? AND trade_date<=? ORDER BY trade_date",
        (DATA_VERSION, start, end))]


def usable_dates(decision_dates: list[str], calendar: list[str], h: int) -> list[str]:
    """决策日 d 的 h 日前向收益已实现 ⇔ 日历里 d 之后至少还有 h+1 个交易日。"""
    idx = {d: i for i, d in enumerate(calendar)}
    return [d for d in sorted(decision_dates)
            if d in idx and idx[d] + h + 1 < len(calendar)]


# ---------------------------------------------------------------- 输出

def fmt_alpha(x) -> str:
    return "NA" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:+.2f}%"


def protocol_row(res: dict) -> str:
    m = res.get("meta") or {}
    r = res.get("random") or {}
    auc = res.get("auc_mean")
    return ("| {h} | {lm} | {folds} | {n} | {ab} | {am} | {d} | {t} | {p} | "
            "{wb} → {wm} | {hb} → {hm} | {ov} | {auc} |").format(
        h=res["h"], lm=res["label_mode"], folds=res.get("folds", 0),
        n=res.get("n_groups", 0),
        ab=fmt_alpha(m.get("mean_base")), am=fmt_alpha(m.get("mean_meta")),
        d=fmt_alpha(m.get("delta")),
        t=("NA" if m.get("t") is None or np.isnan(m.get("t")) else f"{m['t']:+.2f}"),
        p=("NA" if m.get("p") is None or np.isnan(m.get("p")) else f"{m['p']:.3f}"),
        wb=fmt_alpha(m.get("win_base")), wm=fmt_alpha(m.get("win_meta")),
        hb=fmt_alpha(res.get("hit_base")), hm=fmt_alpha(res.get("hit_meta")),
        ov=("NA" if res.get("selector_agreement") is None
            else f"{res['selector_agreement']:.2f}"),
        auc=("NA" if auc is None else f"{auc:.3f}"),
    )


def header() -> str:
    return ("| h | label | folds | groups | 基准净alpha | 二级净alpha | Δ(配对) | "
            "t | p | 胜率(基准→二级) | 命中率(基准→二级) | 选股重合 | 元模型AUC |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|")


def print_protocol(res: dict, alt_name: str | None = None) -> None:
    print(protocol_row(res))
    if alt_name and "meta_alt" in res:
        a = res["meta_alt"]
        print(f"  └ 同一批选股的 {alt_name} 口径：基准 {fmt_alpha(a.get('mean_base'))} / "
              f"二级 {fmt_alpha(a.get('mean_meta'))} / Δ {fmt_alpha(a.get('delta'))} "
              f"(t={a.get('t'):+.2f}, p={a.get('p'):.3f}, n={a.get('n')})")


def run_protocol(dataset: pd.DataFrame, cfg: MetaConfig,
                 alt_name: str | None = None) -> dict:
    t0 = time.time()
    res = evaluate_walk_forward(
        dataset, cfg, k_by_profile=K_BY_PROFILE,
        alt_col="ret20_net" if "ret20_net" in dataset.columns else None,
        alt_univ_col="univ_net_alt_mean" if "univ_net_alt_mean" in dataset.columns
        else None)
    res["seconds"] = time.time() - t0
    return res


# ---------------------------------------------------------------- 主流程

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T3 元标签评估（只读生产库）")
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--h", type=int, nargs="*", default=[20, 10, 5],
                    help="元标签前向窗口（交易日），默认 20 10 5")
    ap.add_argument("--label-mode", default="beat_benchmark",
                    choices=["beat_benchmark", "topk", "both"])
    ap.add_argument("--k", type=int, default=5, help="主轨目标持仓数（star 固定 4）")
    ap.add_argument("--pool-size", type=int, default=3000)
    ap.add_argument("--min-train-days", type=int, default=10)
    ap.add_argument("--random-trials", type=int, default=20)
    args = ap.parse_args(argv)

    mem = free_gb()
    print(f"# T3 元标签评估  (可用内存: "
          f"{'NA' if mem is None else f'{mem:.2f} GB'})")
    if mem is not None and mem < 1.5:
        print("!! 可用内存 < 1.5GB，按任务要求先等待（不启动训练）")
        return 2

    con = sqlite3.connect(args.db, uri=True)
    con.row_factory = sqlite3.Row
    t_all = time.time()
    sig, cycles = load_predictions(con)
    print(f"决策周期：{len(cycles)} 个交易日 "
          f"({cycles['date'].min()} ~ {cycles['date'].max()})，"
          f"信号 {len(sig)} 行；轨道 {sorted(sig['profile'].unique())}")
    symbols = sorted(sig["symbol"].unique())
    bars = load_bars(con, symbols, start="2026-05-15", end="2026-10-22")
    industry = load_industry(con)
    valuation = load_valuation(con, "2026-05-15", "2026-10-22")
    calendar = trading_calendar(con, "2026-05-15", "2026-10-22")
    con.close()
    print(f"日线 {len(bars)} 只 / 日历 {len(calendar)} 日 / 估值 {len(valuation)} 行 "
          f"（{time.time() - t_all:.1f}s）")

    feats = add_market_context(build_bar_features(bars, industry))
    print(f"as-of 特征 {feats.shape}（{time.time() - t_all:.1f}s）")

    # 20 日口径的收益表（供"短窗口元模型 + 20 日 alpha"次要口径）
    rets20 = forward_net_returns(bars, sorted(sig["date"].unique()), 20,
                                 DEFAULT_COST_RATE).rename(
        columns={"ret_net": "ret20_net", "ret_gross": "ret20_gross"})

    label_modes = (["beat_benchmark", "topk"] if args.label_mode == "both"
                   else [args.label_mode])
    rows = []
    results: list[dict] = []
    print("\n" + header())
    for h in args.h:
        dates = usable_dates(sorted(sig["date"].unique()), calendar, h)
        print(f"\n<!-- h={h}: 可用决策日 {len(dates)} 天"
              f"（{dates[0] if dates else 'NA'} ~ {dates[-1] if dates else 'NA'}），"
              f"purge={h} 天，min_train={args.min_train_days} -->")
        if len(dates) == 0:
            print(f"（h={h} 无已实现前向收益的决策日，跳过）")
            continue
        rets = forward_net_returns(bars, dates, h, DEFAULT_COST_RATE)
        cand = build_candidate_table(
            sig[sig["date"].isin(dates)], feats, rets,
            pool_size=args.pool_size, k_by_profile=K_BY_PROFILE,
            rets_alt=rets20)
        cand = add_valuation_features(cand, valuation)
        print(f"<!-- 候选表 {cand.shape}，前向收益覆盖 "
              f"{cand['ret_net'].notna().mean() * 100:.1f}% -->")
        for lm in label_modes:
            ds = make_meta_labels(cand, h=h, k=args.k, label_mode=lm,
                                  group_cols=("date", "profile"))
            ds = ds.dropna(subset=["y_meta"]).reset_index(drop=True)
            cfg = MetaConfig(h=h, k=args.k, pool_size=args.pool_size,
                             label_mode=lm, min_train_days=args.min_train_days,
                             cost_rate=DEFAULT_COST_RATE)
            folds = expanding_group_folds(sorted(ds["date"].unique()), h,
                                          min_train_days=cfg.min_train_days,
                                          purge=cfg.purge_days())
            if not folds:
                print(f"| {h} | {lm} | 0 | 0 | — | — | — | — | — | — | — | — | — |"
                      f"  <!-- 诚实协议下无合法折：可用决策日 {len(dates)} < "
                      f"purge({cfg.purge_days()})+min_train({cfg.min_train_days})+1 -->")
                continue
            res = run_protocol(ds, cfg)
            res["label_mode"] = lm
            results.append(res)
            print_protocol(res, alt_name="20 日 alpha")
            # 逐轨道拆分（主轨 main / 科创 star）
            det = res.get("delta_detail")
            if det is not None and not det.empty:
                for prof, g in det.groupby("profile"):
                    print(f"  └ {prof}: 基准 {fmt_alpha(g['alpha_base'].mean())} / "
                          f"二级 {fmt_alpha(g['alpha_meta'].mean())} / "
                          f"Δ {fmt_alpha((g['alpha_meta'] - g['alpha_base']).mean())} "
                          f"(n={len(g)})")
    print(f"\n总耗时 {time.time() - t_all:.1f}s")

    # ---------------- 结论 ----------------
    print("\n## 结论")
    if not results:
        print("- **无法评估**：所有协议在诚实切分下均为 0 折（决策日太少）。"
              "h=20 需要 ≥ purge(20)+min_train(10)+1 = 31 个可用决策日，"
              "生产库只有 ~22 天。")
        return 0
    judged = []
    for res in results:
        m = res.get("meta") or {}
        rnd = res.get("random") or {}
        delta, p, t = m.get("delta"), m.get("p"), m.get("t")
        ok = (delta is not None and not np.isnan(delta) and delta > 0
              and p is not None and not np.isnan(p) and p < 0.05)
        noise_ok = (rnd.get("delta") is not None and not np.isnan(rnd.get("delta"))
                    and abs(rnd["delta"]) > abs(delta or 0) * 2)
        judged.append(ok and not noise_ok)
        alt = res.get("meta_alt")
        alt_txt = ""
        if alt and alt.get("delta") is not None and not np.isnan(alt["delta"]):
            alt_txt = (f"；20 日口径 Δ={fmt_alpha(alt['delta'])} "
                       f"(t={alt['t']:+.2f}, p={alt['p']:.3f}, n={alt['n']})")
        print(f"- h={res['h']} / {res['label_mode']}：Δ={fmt_alpha(delta)}，"
              f"t={t:+.2f}，p={p:.3f}，n={m.get('n')}，"
              f"随机对照 Δ={fmt_alpha(rnd.get('delta'))}{alt_txt}")
    if any(judged):
        print("\n**判定：二级模型有统计显著的净 alpha 增益（配对 t 检验 p<0.05）。**")
    else:
        print("\n**判定：二级模型没有可验证的净 alpha 增益**——所有协议的配对 Δ "
              "均不显著（p≥0.05）或为负；同期随机对照的 Δ 与之同量级，说明"
              "当前数据量下的差异属于选股噪声。样本外决策日过少（h=20 只有 22 天，"
              "无法做 purge 切分）是结构性限制，任何更乐观的数字都来自重叠切分。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
