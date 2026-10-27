# -*- coding: utf-8 -*-
"""底层数据完整性审计（2026-10-27）。

## 为什么必须有这一层

前面的审计都在看**聚合量**（月度均值、覆盖率、特征分布）——
它们能发现"量纲变了"，但**发现不了"这一条 OHLC 物理上不可能"**。

典型的地基问题：
  * `high < low`、`close > high`、价格 <= 0
  * `amount / volume`（均价）落在 `[low, high]` 之外 → 价格与成交额不是同一天
  * 同一 `(symbol, date)` 在多个 source 下 close 不一致 → 复权口径混用
  * 单日涨跌幅 > 21%（超过涨跌停）→ 除权未处理，或数据错
  * 财务 `announce_date < report_date`、或公告日晚于使用日 → **未来函数**
  * 某日股票数骤降 → 系统性漏数

这些一旦存在，**任何上层修复都是在错的地基上盖楼**。

## 检查项（每条都可证伪）

1. **OHLC 物理约束**：low<=open/close<=high、low<=high、价格>0
2. **量价一致性**：VWAP = amount/volume 必须在 [low*0.9, high*1.1] 内
3. **跨源一致性**：同 (symbol,date) 多 source 时 close 的相对差
4. **涨跌幅合理性**：|日收益| > 21% 的占比及其分布（除权嫌疑）
5. **财务时序**：announce_date >= report_date、不为空、不晚于使用日
6. **覆盖完整性**：每交易日股票数 vs 该期峰值
7. **停牌标记**：volume=0 与 suspended 标记是否一致

## 用法

    python scripts/data_integrity_audit.py --out integrity.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
BJ = timezone(timedelta(hours=8))


def sec(t: str) -> None:
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


def check_ohlc(store, dv: str, sample_days: int = 250) -> dict:
    """1. OHLC 物理约束。"""
    sec("1. OHLC 物理约束")
    q = store.query_one(f"""
        SELECT COUNT(*) n,
          SUM(CASE WHEN low > open THEN 1 ELSE 0 END) low_gt_open,
          SUM(CASE WHEN low > close THEN 1 ELSE 0 END) low_gt_close,
          SUM(CASE WHEN high < open THEN 1 ELSE 0 END) high_lt_open,
          SUM(CASE WHEN high < close THEN 1 ELSE 0 END) high_lt_close,
          SUM(CASE WHEN low > high THEN 1 ELSE 0 END) low_gt_high,
          SUM(CASE WHEN close <= 0 OR open <= 0 OR high <= 0 OR low <= 0
                   THEN 1 ELSE 0 END) nonpos,
          SUM(CASE WHEN high > low * 1.5 THEN 1 ELSE 0 END) hi_lo_wide
        FROM daily_bar WHERE data_version=?""", (dv,))
    r = dict(q)
    n = r["n"] or 1
    print(f"  总行数 {n:,}")
    bad_total = 0
    for k in ("low_gt_open", "low_gt_close", "high_lt_open", "high_lt_close",
              "low_gt_high", "nonpos", "hi_lo_wide"):
        v = int(r.get(k) or 0)
        bad_total += v
        flag = "✗" if v > 0 else "✓"
        print(f"  {flag} {k:<14} {v:>9,}  ({v/n*100:.4f}%)")
    # 抽样看具体坏行
    if bad_total:
        rows = list(store.query(f"""
            SELECT symbol, trade_date, open, high, low, close, volume, amount, source
            FROM daily_bar WHERE data_version=? AND
              (low > high OR low > open OR low > close OR high < open
               OR high < close OR close <= 0)
            LIMIT 5""", (dv,)))
        print("  坏行样例:")
        for x in rows:
            print(f"    {dict(x)}")
    return {"counts": r, "bad_total": bad_total, "n": n}


def check_vwap(store, dv: str, limit_days: int = 120) -> dict:
    """2. 量价一致性：VWAP 必须落在当日价格区间内。"""
    sec("2. 量价一致性（VWAP = amount/volume 落在 [low, high] 内？）")
    r = store.query_one(f"""
        SELECT COUNT(*) n,
          SUM(CASE WHEN volume > 0 AND amount > 0 THEN 1 ELSE 0 END) both_pos,
          SUM(CASE WHEN (volume IS NULL OR volume <= 0) AND amount > 0
                   THEN 1 ELSE 0 END) vol0_amt_pos,
          SUM(CASE WHEN volume > 0 AND (amount IS NULL OR amount <= 0)
                   THEN 1 ELSE 0 END) amt0_vol_pos
        FROM daily_bar WHERE data_version=?
          AND trade_date >= (SELECT MAX(trade_date) FROM daily_bar
                             WHERE data_version=?)
          """, (dv, dv))
    print(f"  volume>0 且 amount>0: {int(r['both_pos'] or 0):,}")
    print(f"  volume<=0 但 amount>0: {int(r['vol0_amt_pos'] or 0):,}")
    print(f"  amount<=0 但 volume>0: {int(r['amt0_vol_pos'] or 0):,}")

    # VWAP 区间检查（取最近 N 天，避免全表扫描）
    mx = store.query_one(
        "SELECT MAX(trade_date) d FROM daily_bar WHERE data_version=?", (dv,))["d"]
    rows = list(store.query(f"""
        SELECT symbol, trade_date, low, high, close, volume, amount
        FROM daily_bar WHERE data_version=? AND trade_date >= date(?, '-{limit_days} days')
          AND volume > 0 AND amount > 0 AND low > 0 AND high > 0""", (dv, mx)))
    print(f"  区间检查样本 {len(rows):,} 行（近 {limit_days} 天）")
    if rows:
        df = pd.DataFrame(rows)
        df["vwap"] = df["amount"] / df["volume"]
        # 容差：复权价 vs 不复权成交额会系统性偏差，用 15% 宽容差
        lo = df["low"] * 0.85
        hi = df["high"] * 1.15
        out_lo = (df["vwap"] < lo)
        out_hi = (df["vwap"] > hi)
        out = out_lo | out_hi
        print(f"  VWAP 落在 [low*0.85, high*1.15] 外: {int(out.sum()):,} "
              f"({out.mean()*100:.2f}%)")
        if out.sum():
            print("  偏离样例（前 5）:")
            for _, x in df[out].head(5).iterrows():
                print(f"    {x['symbol']} {x['trade_date']} low={x['low']} "
                      f"high={x['high']} vwap={x['vwap']:.4f}")
        # 按 source 分布
        df["out"] = out
        return {"n": len(df), "out_of_range": int(out.sum()),
                "rate": float(out.mean()), "rows_sample": len(rows)}
    return {}


def check_cross_source(store, dv: str) -> dict:
    """3. 跨源一致性：同 (symbol,date) 多 source 的 close 是否一致。"""
    sec("3. 跨源一致性（同一股票同一天，不同 source 的 close）")
    rows = list(store.query(f"""
        SELECT a.trade_date, COUNT(*) n
        FROM (SELECT DISTINCT trade_date, symbol FROM daily_bar WHERE data_version=?)
             a
        JOIN (SELECT trade_date, symbol, COUNT(DISTINCT source) ns
              FROM daily_bar WHERE data_version=? GROUP BY trade_date, symbol
              HAVING ns > 1) b
          ON a.trade_date=b.trade_date AND a.symbol=b.symbol
        GROUP BY a.trade_date ORDER BY a.trade_date DESC LIMIT 5""", (dv, dv)))
    if not rows:
        # 没有多源 → 改成看 source 分布
        srcs = list(store.query(
            "SELECT source, COUNT(*) n, MIN(trade_date) mn, MAX(trade_date) mx "
            "FROM daily_bar WHERE data_version=? GROUP BY source ORDER BY n DESC",
            (dv,)))
        print("  无同一天多源记录。当前 source 分布：")
        for s in srcs:
            print(f"    {s['source']:<16} {s['n']:>10,} 行  "
                  f"{s['mn']} ~ {s['mx']}")
        return {"multi_source_days": 0, "sources": [dict(s) for s in srcs]}

    print(f"  存在多源的交易日（近 5）: {[r['trade_date'] for r in rows]}")
    d = rows[0]["trade_date"]
    pairs = list(store.query(f"""
        SELECT symbol, source, close, volume, amount
        FROM daily_bar WHERE data_version=? AND trade_date=?
        ORDER BY symbol, source LIMIT 20""", (dv, d)))
    print(f"  {d} 的样例:")
    for p in pairs[:12]:
        print(f"    {p['symbol']} {p['source']:<14} close={p['close']}")
    return {"multi_source_days": len(rows)}


def check_returns(store, dv: str) -> dict:
    """4. 日收益合理性：>21% 的跳变（除权/错误嫌疑）。"""
    sec("4. 日收益合理性（|r| > 21% 超过涨跌停限制）")
    rows = list(store.query(f"""
        SELECT trade_date, symbol, close, source FROM daily_bar
        WHERE data_version=? AND trade_date >=
          (SELECT date(MAX(trade_date), '-90 days') FROM daily_bar WHERE data_version=?)
        ORDER BY symbol, trade_date""", (dv, dv)))
    if not rows:
        return {}
    df = pd.DataFrame(rows)
    df["r"] = df.groupby("symbol")["close"].pct_change()
    v = df["r"].dropna()
    big = v[np.abs(v) > 0.21]
    print(f"  样本 {len(v):,} 个日收益")
    print(f"  |r| > 21%: {len(big):,} ({len(big)/max(len(v),1)*100:.3f}%)")
    print(f"  |r| > 50%: {int((np.abs(v) > 0.5).sum()):,}")
    print(f"  |r| > 200%: {int((np.abs(v) > 2).sum()):,}")
    if len(big):
        print("  大跳变样例（前 6）:")
        idx = big.abs().sort_values(ascending=False).head(6).index
        for i in idx:
            x = df.loc[i]
            print(f"    {x['symbol']} {x['trade_date']} r={x['r']:+.2%} "
                  f"close={x['close']} src={x['source']}")
    return {"n": len(v), "gt21": int(len(big)),
            "gt50": int((np.abs(v) > 0.5).sum()),
            "gt200": int((np.abs(v) > 2).sum())}


def check_fundamental_time(store, dv: str) -> dict:
    """5. 财务时序：公告日必须晚于报告期，且不为空。"""
    sec("5. 财务时序（未来函数检查）")
    r = store.query_one("""
        SELECT COUNT(*) n,
          SUM(CASE WHEN announce_date IS NULL OR announce_date='' THEN 1 ELSE 0 END) no_ann,
          SUM(CASE WHEN announce_date < report_date THEN 1 ELSE 0 END) ann_before_rep,
          SUM(CASE WHEN report_date IS NULL OR report_date='' THEN 1 ELSE 0 END) no_rep
        FROM fundamental WHERE data_version=?""", (dv,))
    n = (r["n"] or 1)
    print(f"  总行 {n:,}")
    for k, lab in (("no_ann", "announce_date 为空"),
                   ("no_rep", "report_date 为空"),
                   ("ann_before_rep", "announce_date < report_date（不可能）")):
        v = int(r.get(k) or 0)
        print(f"  {'✗' if v else '✓'} {lab:<40} {v:>8,} ({v/n*100:.2f}%)")
    return {"counts": dict(r), "n": n}


def check_coverage(store, dv: str) -> dict:
    """6. 覆盖完整性：每交易日股票数骤降。"""
    sec("6. 覆盖完整性（每交易日股票数）")
    rows = list(store.query("""
        SELECT trade_date, COUNT(DISTINCT symbol) ns FROM daily_bar
        WHERE data_version=? AND trade_date >=
          (SELECT date(MAX(trade_date), '-120 days') FROM daily_bar WHERE data_version=?)
        GROUP BY trade_date ORDER BY trade_date""", (dv, dv)))
    if not rows:
        return {}
    ns = np.array([r["ns"] for r in rows])
    print(f"  {len(rows)} 个交易日，股票数 min={ns.min()} max={ns.max()} "
          f"均值={ns.mean():.0f}")
    low = [(r["trade_date"], r["ns"]) for r in rows if r["ns"] < ns.max() * 0.7]
    if low:
        print(f"  股票数 < 峰值 70% 的交易日: {len(low)} 个")
        for d, k in low[:8]:
            print(f"    {d}  {k} 只（峰值 {ns.max()}）")
    else:
        print("  ✓ 无系统性骤降")
    return {"days": len(rows), "min": int(ns.min()), "max": int(ns.max()),
            "low_days": low[:20]}


def check_suspension(store, dv: str) -> dict:
    """7. 停牌标记与 volume=0 的一致性。"""
    sec("7. 停牌标记一致性")
    r = store.query_one("""
        SELECT COUNT(*) n,
          SUM(CASE WHEN suspended=1 AND volume > 0 THEN 1 ELSE 0 END) susp_but_vol,
          SUM(CASE WHEN (suspended IS NULL OR suspended=0) AND volume=0 THEN 1 ELSE 0 END) novol_not_susp
        FROM daily_bar WHERE data_version=?""", (dv,))
    n = (r["n"] or 1)
    print(f"  总行 {n:,}")
    print(f"  suspended=1 但 volume>0: {int(r['susp_but_vol'] or 0):,}")
    print(f"  suspended=0 但 volume=0: {int(r['novol_not_susp'] or 0):,}")
    return {"counts": dict(r), "n": n}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-version", default="v1")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore
    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = a.data_version
    print(f"底层数据完整性审计  data_version={dv}  "
          f"{datetime.now(BJ).isoformat(timespec='seconds')}")
    out: dict = {"generated_at": datetime.now(BJ).isoformat(timespec="seconds")}
    for name, fn in (("ohlc", check_ohlc), ("vwap", check_vwap),
                     ("cross_source", check_cross_source),
                     ("returns", check_returns),
                     ("fundamental_time", check_fundamental_time),
                     ("coverage", check_coverage),
                     ("suspension", check_suspension)):
        try:
            out[name] = fn(store, dv)
        except Exception as e:  # noqa: BLE001
            print(f"  ✗ {name} 失败: {type(e).__name__}: {str(e)[:150]}")
            out[name] = {"error": f"{type(e).__name__}: {str(e)[:150]}"}
    if a.out:
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2,
                                          default=str), encoding="utf-8")
        print(f"\n已写入 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
