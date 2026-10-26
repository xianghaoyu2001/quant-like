# -*- coding: utf-8 -*-
"""趋势过滤 A/B：模型 Top-K 在不同趋势过滤下的净 alpha 差异（2026-10-26）。

## 背景

矩阵实验已证伪"模型做空动量"假设（no_mom t=-3.24 显著更差）。当前最强线索：
模型 IC=0.105 不低，但 Top-K 净 alpha 只有 +0.25%/20d。可能机制是
**趋势过滤把模型的高分股系统性拦掉**——模型按反转排序（高分=超跌），
而趋势过滤要求 `close>MA20`（上升趋势），两者方向冲突。

## 判据

同一模型、同一面板、同一成本，只改"买入候选的过滤规则"：

  A base      不过滤（模型 Top-K 全买）
  B loose     仅 close>MA20                     ← 生产当前
  C strict    close>MA20 且 MA20>MA60
  D cliff     close > MA250*0.75 才拦（只挡断崖式下跌）
  E none_bear 同 B，但熊市跳过（生产已有此逻辑，单独量化其贡献）

**注意**：生产在候选被拦后**不回补**（名额空着），所以这里也按"买剩余集合"算，
不是用下一个候选填满 K。

## 用法

    python scripts/trend_filter_ab.py [--days 162] [--k 5] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def _hac_se(x, lag: int = 20):
    """Newey-West (Bartlett) 标准误——重复持有期下修正自相关。"""
    arr = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    n = len(arr)
    if n < 3:
        return None
    xc = arr - arr.mean()
    var = float(np.dot(xc, xc) / n)
    L = int(min(max(1, lag), n - 1))
    for h in range(1, L + 1):
        w = 1.0 - h / (L + 1)
        var += 2.0 * w * float(np.dot(xc[h:], xc[:-h]) / n)
    return float(math.sqrt(max(var, 0.0) / n))


def _paired(a: list, b: list, lag: int = 20) -> dict:
    """逐日配对的 Δ 检验（朴素 t + HAC t）。"""
    n = min(len(a), len(b))
    if n < 3:
        return {"n": n, "mean": None, "t": None, "t_hac": None}
    d = np.asarray(a[:n], dtype=float) - np.asarray(b[:n], dtype=float)
    m = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n) if sd > 0 else None
    se_h = _hac_se(d, lag=lag)
    return {"n": n, "mean": m,
            "t": (m / se) if se else None,
            "se": se,
            "t_hac": (m / se_h) if se_h else None,
            "se_hac": se_h}


def _load_bars(store, dv: str, symbols: list[str], start: str, end: str) -> dict:
    """{symbol: DataFrame(trade_date, close)} — 供 MA 计算。"""
    if not symbols:
        return {}
    out: dict[str, list] = {}
    # 分批 IN，避免 SQLite 变量上限
    for i in range(0, len(symbols), 800):
        chunk = symbols[i:i + 800]
        ph = ",".join("?" * len(chunk))
        rows = store.query(
            f"SELECT symbol, trade_date, close FROM daily_bar "
            f"WHERE data_version=? AND trade_date>=? AND trade_date<=? "
            f"AND symbol IN ({ph})", [dv, start, end] + list(chunk))
        for r in rows:
            out.setdefault(r["symbol"], []).append((r["trade_date"], r["close"]))
    bars = {}
    for sym, vals in out.items():
        df = pd.DataFrame(vals, columns=["trade_date", "close"])
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        df = df.dropna().sort_values("trade_date").reset_index(drop=True)
        if len(df):
            bars[sym] = df
    return bars


def _precompute_ma(bars: dict) -> dict:
    """一次性预计算每只股票的逐日均线。

    2026-10-26 性能修复：初版 `_ma_state` 对**每个评估日**都重算全部股票的
    rolling(20/60/250)，复杂度 O(日期数 × 股票数 × 窗口) ≈ 162 × 3189 次滚动，
    实测跑到几十分钟仍未完成。改为每只股票只算一次，再按日期查表。
    返回 {symbol: {trade_date: (close, ma20, ma60, ma250)}}。
    """
    out: dict[str, dict] = {}
    for sym, df in bars.items():
        c = df["close"]
        ma20 = c.rolling(20).mean()
        ma60 = c.rolling(60).mean()
        ma250 = c.rolling(250).mean()
        out[sym] = {
            str(d): (float(cc), float(m20), float(m60),
                     (float(m250v) if pd.notna(m250v) else None))
            for d, cc, m20, m60, m250v in zip(
                df["trade_date"], c, ma20, ma60, ma250)
        }
    return out


def run(days: int = 162, k: int = 5, out_json: str | None = None) -> int:
    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore
    from aiq.ml import registry
    from aiq.ml.lgb_model import predict
    from aiq.ml.registry import resolve_model_path
    from eval_ab import build_panel

    cfg = load_config()
    data_dir = Path(cfg["paths"]["data_dir"])
    store = SqliteStore(data_dir / cfg["paths"]["db_file"])
    dv = registry.current_data_version()

    print("=" * 78)
    print("趋势过滤 A/B（同一模型 / 同一面板 / 同一成本，只改买入过滤规则）")
    print("=" * 78)

    t0 = time.time()
    panel = build_panel(cfg, store, "main", days=days, verbose=True)
    frame = panel["frame"]
    eval_dates = list(panel["eval_dates"])
    target_col = panel["raw_target"]
    cost_rate = float(panel["cost_rate"])
    print(f"\n面板：{len(frame):,} 行 / {len(eval_dates)} 个评估日 "
          f"/ 目标列 {target_col} / 成本 {cost_rate:.4%}  "
          f"（{time.time()-t0:.0f}s）")

    # 模型
    row = store.query_one(
        "SELECT model_version, path FROM model_registry "
        "WHERE kind='lgb' AND profile='main' AND (status IS NULL OR status!='retired') "
        "AND regime IS NULL ORDER BY trained_at DESC LIMIT 1")
    if not row:
        print("✗ 注册表无在役 main 模型")
        return 1
    mpath = resolve_model_path(row["path"], data_dir)
    print(f"模型：{row['model_version']}  {mpath}")

    t1 = time.time()
    scores = predict(mpath, frame)
    frame = frame.copy()
    frame["_score"] = np.asarray(scores, dtype=float)
    print(f"打分完成（{time.time()-t1:.0f}s）")

    # bars（窗口前推 400 个自然日足够覆盖 MA250）
    syms = sorted(frame["symbol"].astype(str).unique())
    start = (pd.Timestamp(min(eval_dates)) - pd.Timedelta(days=420)).strftime("%Y-%m-%d")
    end = str(max(eval_dates))
    t2 = time.time()
    bars = _load_bars(store, dv, syms, start, end)
    ma_map = _precompute_ma(bars)      # 一次性预计算（性能关键）
    print(f"日线：{len(bars):,} 只（{start} ~ {end}），均线预计算 {len(ma_map):,} 只"
          f"（{time.time()-t2:.0f}s）")

    variants = ["base", "loose", "strict", "cliff"]
    series = {v: [] for v in variants}
    dates_used = []

    for d in eval_dates:
        sub = frame[frame["date"] == d]
        if len(sub) < max(50, k * 5):
            continue
        y = pd.to_numeric(sub[target_col], errors="coerce")
        ok = y.notna()
        sub = sub[ok]
        y = y[ok]
        if len(sub) < max(50, k * 5):
            continue
        order = np.argsort(-sub["_score"].to_numpy(dtype=float))
        top = sub.iloc[order[:k]]
        med = float(np.median(y.to_numpy(dtype=float)))
        st = ma_map  # 查表：st[sym][date] -> (close, ma20, ma60, ma250)

        def _alpha(mask_fn) -> float | None:
            keep = []
            for _, r in top.iterrows():
                s = str(r["symbol"])
                info = (st.get(s) or {}).get(d)
                if mask_fn(info):
                    keep.append(float(r[target_col]))
            if not keep:
                return None
            return float(np.mean(keep)) - med

        vals = {
            "base": _alpha(lambda m: True),
            "loose": _alpha(lambda m: m is not None and m[0] > m[1]),
            "strict": _alpha(lambda m: m is not None and m[0] > m[1] and m[1] > m[2]),
            "cliff": _alpha(lambda m: m is not None and (
                m[3] is None or m[0] > m[3] * 0.75)),
        }
        if vals["base"] is None:
            continue
        # 缺值用 0 填充会污染配对；这里要求 base 有效，其余缺则记为 NaN 后跳过该日
        if any(v is None for v in vals.values()):
            continue
        dates_used.append(d)
        for v in variants:
            series[v].append(vals[v])

    n = len(dates_used)
    print(f"\n有效交易日 {n}（Top-K={k}）")

    def summary(name: str) -> dict:
        x = np.asarray(series[name], dtype=float)
        net = x - cost_rate          # 每期一次完整往返
        return {"n": n, "gross_mean": float(x.mean()),
                "net_mean": float(net.mean()),
                "hit": float((net > 0).mean()),
                "std": float(x.std(ddof=1)) if n > 1 else None}

    rows = {v: summary(v) for v in variants}
    print(f"\n{'变体':<10} {'毛alpha':>10} {'净alpha':>10} {'胜率':>7} {'vs base(净)':>12}")
    print("-" * 56)
    for v in variants:
        r = rows[v]
        delta = r["net_mean"] - rows["base"]["net_mean"]
        print(f"{v:<10} {r['gross_mean']:>+10.4%} {r['net_mean']:>+10.4%} "
              f"{r['hit']:>7.1%} {delta:>+12.4%}")

    print(f"\n{'配对检验（vs base，Δ=该变体-base 的逐日净 alpha）':<52}")
    print("-" * 78)
    print(f"{'变体':<10} {'n':>4} {'Δ净alpha':>11} {'t朴素':>9} {'t_HAC':>9}  判定")
    tests = {}
    for v in variants:
        if v == "base":
            continue
        t = _paired(series[v], series["base"])
        tests[v] = t
        th = t["t_hac"]
        if th is None:
            verdict = "无法判定"
        elif abs(th) >= 3.0:
            verdict = "BETTER" if th > 0 else "WORSE"
        elif abs(th) >= 1.5:
            verdict = "weak_better" if th > 0 else "weak_worse"
        else:
            verdict = "same"
        ts = f"{t['t']:.2f}" if t["t"] is not None else "NA"
        ths = f"{th:.2f}" if th is not None else "NA"
        print(f"{v:<10} {t['n']:>4} {t['mean']:>+11.4%} {ts:>9} {ths:>9}  {verdict}")

    out = {"days": days, "k": k, "n_days": n,
           "model": row["model_version"], "cost_rate": cost_rate,
           "summary": rows, "tests": tests,
           "dates": dates_used,
           "series": {v: series[v] for v in variants}}
    if out_json:
        Path(out_json).write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                  encoding="utf-8")
        print(f"\n结果已写入 {out_json}")

    print("\n" + "=" * 78)
    print("判读要点：")
    print("  - base = 模型 Top-K 全买；其余变体 = 过滤后剩余集合（生产不回补名额）")
    print("  - 净 alpha 已扣一次完整往返成本")
    print("  - 20 日标签高度重叠 → 以 t_HAC 为准（|t|>=3 才算显著）")
    print("=" * 78)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=162)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    return run(days=a.days, k=a.k, out_json=a.json)


if __name__ == "__main__":
    raise SystemExit(main())
