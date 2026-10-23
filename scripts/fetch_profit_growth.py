# -*- coding: utf-8 -*-
"""抓取季度净利润 → `profit` 表（供"净利润同比"因子使用）。

## 为什么补这个因子

`fundamental.net_profit_yoy` 在表里**全空**（0/427,115 行），而特征管道早已把
它接进模型（`fundamental.py` 的 `_FUND_COLS`，且列在 `_INDUSTRY_NEUTRAL_COLS`
里做行业中性化）。现有基本面只有 roe / revenue_yoy / pe / pb / ps / market_cap——
**营收同比 ≠ 利润同比**：毛利率变化会让两者背离，而后者才是盈利质量的核心。

## 数据源

baostock `query_profit_data(code, year, quarter)`：
  - `statDate` —— 报告期（如 2025-06-30）
  - `pubDate`  —— 公告日（**用它做 as-of，防未来**）
  - `netProfit` —— 净利润（元）

写表后由 `backfill_fundamental.py` 计算同比并回填 `fundamental.net_profit_yoy`。

## 用法（服务器 Linux 上并发）

    python scripts/fetch_profit_growth.py --workers 10
"""
from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

YEARS = list(range(2019, 2027))
QUARTERS = (1, 2, 3, 4)


def _to_bs_code(sym: str) -> str:
    s = str(sym).zfill(6)
    if s.startswith(("600", "601", "603", "605", "688", "689", "900")):
        return f"sh.{s}"
    if s.startswith(("000", "001", "002", "003", "300", "301", "200")):
        return f"sz.{s}"
    if s.startswith(("4", "8")):
        return f"bj.{s}"
    return f"sz.{s}"


def _fetch_one(sym: str) -> list[tuple]:
    import baostock as bs

    out: list[tuple] = []
    code = _to_bs_code(sym)
    try:
        lg = bs.login()
        if lg.error_code != "0":
            return out
    except Exception:  # noqa: BLE001
        return out
    try:
        for y in YEARS:
            for q in QUARTERS:
                try:
                    rs = bs.query_profit_data(code=code, year=y, quarter=q)
                    if rs.error_code != "0":
                        continue
                    idx = {f: i for i, f in enumerate(rs.fields)}
                    i_st, i_pub = idx.get("statDate"), idx.get("pubDate")
                    i_np = idx.get("netProfit")
                    if i_st is None or i_np is None:
                        continue
                    while rs.next():
                        r = rs.get_row_data()
                        st = (r[i_st] or "").strip()
                        np_ = (r[i_np] or "").strip()
                        pub = (r[i_pub] or "").strip() if i_pub is not None else ""
                        if not st or not np_:
                            continue
                        try:
                            v = float(np_)
                        except ValueError:
                            continue
                        out.append((str(sym).zfill(6), st, pub or st, v, "baostock"))
                except Exception:  # noqa: BLE001
                    continue
    finally:
        try:
            bs.logout()
        except Exception:  # noqa: BLE001
            pass
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore

    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    syms = [r["symbol"] for r in store.query(
        "SELECT DISTINCT symbol FROM daily_bar WHERE data_version='v1' ORDER BY symbol")]
    if a.limit:
        syms = syms[: a.limit]
    print(f"股票 {len(syms):,}  并发 {a.workers}", flush=True)

    store._conn.execute(
        "CREATE TABLE IF NOT EXISTS profit("
        " symbol TEXT NOT NULL, stat_date TEXT NOT NULL, pub_date TEXT,"
        " net_profit REAL NOT NULL, source TEXT, PRIMARY KEY(symbol, stat_date))")
    store._conn.commit()

    rows: list[tuple] = []
    t0 = time.time()
    done = 0
    with Pool(a.workers) as pool:
        for part in pool.imap_unordered(_fetch_one, syms, chunksize=4):
            rows.extend(part)
            done += 1
            if done % 300 == 0:
                print(f"  进度 {done:,}/{len(syms):,}  累计 {len(rows):,} 行  "
                      f"{(time.time() - t0) / 60:.1f} 分钟", flush=True)

    print(f"抓取完成：{len(rows):,} 行  耗时 {(time.time() - t0) / 60:.1f} 分钟")
    if rows:
        store._conn.executemany(
            "INSERT OR REPLACE INTO profit(symbol, stat_date, pub_date, net_profit, source) "
            "VALUES(?,?,?,?,?)", rows)
        store._conn.commit()
        n = store.query_one("SELECT COUNT(*) n FROM profit")["n"]
        ns = store.query_one("SELECT COUNT(DISTINCT symbol) n FROM profit")["n"]
        rng = store.query_one("SELECT MIN(stat_date) a, MAX(stat_date) b FROM profit")
        print(f"表 profit: {n:,} 行 / {ns:,} 只  报告期 {rng['a']} ~ {rng['b']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
