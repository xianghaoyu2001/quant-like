# -*- coding: utf-8 -*-
"""抓取**个股两融明细**（上交所 + 深交所）→ `margin_daily` 表。

## 为什么做这个

现有 104 个因子里**完全没有杠杆维度**：资金流只有主力净额/大单/龙虎榜
（`f_super_large_net`/`f_large_net`/`f_lhb_net`），没有任何两融数据。
两融余额是 A 股散户+游资杠杆的代理变量——余额占流通市值高 = 拥挤、脆弱。

## 数据源（2026-10-24 实测可用）

    ak.stock_margin_detail_sse(date="YYYYMMDD")   → ~2,000 行/日（含 ETF，需过滤）
    ak.stock_margin_detail_szse(date="YYYYMMDD")  → ~2,118 行/日
    → 过滤掉 5/1 开头的基金代码后约 **3,520 只/日**（两融标的数量）

北向个股持股接口（`stock_hsgt_hold_stock_em`）实测已失效（NoneType），不用。

## 产出表

    margin_daily(trade_date, symbol, exchange,
                 margin_bal, margin_buy, margin_repay, short_bal, total_bal)

## 用法

    python scripts/fetch_margin_em.py                # 最近 250 个交易日，可断点续跑
    python scripts/fetch_margin_em.py --limit 5      # 只抓 5 天试跑
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=250, help="回填最近 N 个交易日")
    ap.add_argument("--limit", type=int, default=0, help="只抓前 N 天（试跑）")
    ap.add_argument("--sleep", type=float, default=0.25, help="每次调用间隔秒")
    a = ap.parse_args()

    warnings.filterwarnings("ignore")
    import akshare as ak
    import pandas as pd

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore

    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    store._conn.execute(
        "CREATE TABLE IF NOT EXISTS margin_daily("
        " trade_date TEXT NOT NULL, symbol TEXT NOT NULL, exchange TEXT,"
        " margin_bal REAL, margin_buy REAL, margin_repay REAL,"
        " short_bal REAL, total_bal REAL, PRIMARY KEY(trade_date, symbol))")
    store._conn.commit()

    # 目标日期 = 库内最近 N 个交易日（与日线对齐，避免抓到非交易日）
    rows = store.query(
        f"SELECT DISTINCT trade_date FROM daily_bar WHERE data_version='v1' "
        f"ORDER BY trade_date DESC LIMIT {int(a.days)}")
    dates = sorted(str(r["trade_date"])[:10] for r in rows)
    if not dates:
        print("日线表为空，无法确定交易日")
        return 2
    done = {str(r["trade_date"])[:10] for r in store.query(
        "SELECT DISTINCT trade_date FROM margin_daily")}
    todo = [d for d in dates if d not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"目标 {len(dates)} 天（{dates[0]} ~ {dates[-1]}），已完成 {len(done)} 天，"
          f"待抓 {len(todo)} 天", flush=True)

    total = 0
    for i, d in enumerate(todo, 1):
        compact = d.replace("-", "")
        out: list[tuple] = []
        for ex, fn in (("SSE", ak.stock_margin_detail_sse),
                       ("SZSE", ak.stock_margin_detail_szse)):
            try:
                df = fn(date=compact)
            except Exception as e:  # noqa: BLE001
                print(f"  [{i}/{len(todo)}] {d} {ex}: 抓取失败 {type(e).__name__}",
                      flush=True)
                continue
            if df is None or df.empty:
                continue
            ren = ({"标的证券代码": "symbol", "融资余额": "margin_bal",
                    "融资买入额": "margin_buy", "融资偿还额": "margin_repay",
                    "融券余量": "short_bal"} if ex == "SSE" else
                   {"证券代码": "symbol", "融资余额": "margin_bal",
                    "融资买入额": "margin_buy", "融券余量": "short_bal",
                    "融资融券余额": "total_bal"})
            df = df.rename(columns=ren)
            for _, r in df.iterrows():
                try:
                    sym = str(r.get("symbol", "")).strip().zfill(6)
                except Exception:  # noqa: BLE001
                    continue
                if len(sym) != 6 or not sym.isdigit():
                    continue
                if sym.startswith(("5", "1", "4", "8")):
                    continue          # ETF / 基金 / 北交所，非两融主体

                def num(k: str):
                    if k not in r:
                        return None
                    try:
                        v = float(r[k])
                    except (TypeError, ValueError):
                        return None
                    return v if pd.notna(v) else None

                out.append((d, sym, ex, num("margin_bal"), num("margin_buy"),
                            num("margin_repay"), num("short_bal"), num("total_bal")))
            time.sleep(a.sleep)
        if out:
            store._conn.executemany(
                "INSERT OR REPLACE INTO margin_daily(trade_date, symbol, exchange,"
                " margin_bal, margin_buy, margin_repay, short_bal, total_bal)"
                " VALUES(?,?,?,?,?,?,?,?)", out)
            store._conn.commit()
            total += len(out)
        print(f"  [{i}/{len(todo)}] {d}: {len(out):,} 行", flush=True)

    n = store.query_one("SELECT COUNT(*) n FROM margin_daily")["n"]
    ns = store.query_one("SELECT COUNT(DISTINCT symbol) n FROM margin_daily")["n"]
    nd = store.query_one("SELECT COUNT(DISTINCT trade_date) n FROM margin_daily")["n"]
    rng = store.query_one("SELECT MIN(trade_date) a, MAX(trade_date) b FROM margin_daily")
    print(f"\nmargin_daily: {n:,} 行 / {ns:,} 只 / {nd} 天  "
          f"({rng['a']} ~ {rng['b']})  本次写入 {total:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
