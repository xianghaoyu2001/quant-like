# -*- coding: utf-8 -*-
"""抓取「净利润同比」→ `growth` 表（东财批量业绩报表，20 次调用搞定全市场）。

## 为什么换源

原计划用 baostock `query_growth_data`（每股票每季度一次调用 → 11 万次），
且因"每股票登录"的设计缺陷把服务器与本机 IP 都搞进了黑名单。

东财 `stock_yjbb_em(date=报告期)` 是**批量**接口：一次调用返回该季度
**全部 11,562 只股票**的业绩快报，含：
  - `净利润-同比增长` —— 正是要的因子
  - `最新公告日期`     —— ⚠️ **不是该报告期的披露日**！实测它与
    `fundamental.announce_date` 的中位差是 −333 天（78% 为负），样例显示
    `2025-06-30` 的报告给出的"最新公告日期"是 `2026-08-15`（该股票最近一次公告）。
    因此本脚本抓的 `pub_date` **不可用于 as-of**；as-of 由
    `fundamental.announce_date`（原数据源的真实披露日）决定，回填时按
    `(symbol, report_date)` 更新即可，不引入未来信息。
  - 附赠 `净利润-净利润` / `营业总收入-同比增长` / `净资产收益率` / `销售毛利率`

20 个季度 = 20 次调用，几分钟完成，对数据源压力极小。

## 用法

    python scripts/fetch_growth_em.py            # 2022Q1 ~ 2026Q3
    python scripts/fetch_growth_em.py --limit 2  # 只抓两个季度试跑
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def quarters(start_year: int = 2022, end_year: int = 2026) -> list[str]:
    out = []
    for y in range(start_year, end_year + 1):
        for md in ("0331", "0630", "0930", "1231"):
            out.append(f"{y}{md}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=2022)
    ap.add_argument("--end", type=int, default=2026)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    warnings.filterwarnings("ignore")
    import akshare as ak
    import pandas as pd

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore

    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    store._conn.execute(
        "CREATE TABLE IF NOT EXISTS growth("
        " symbol TEXT NOT NULL, stat_date TEXT NOT NULL, pub_date TEXT,"
        " net_profit_yoy REAL, revenue_yoy REAL, roe REAL, gross_margin REAL,"
        " source TEXT, PRIMARY KEY(symbol, stat_date))")
    # 老库可能已有 growth（baostock 版本，列更少）→ 补列
    _cols = {r[1] for r in store._conn.execute("PRAGMA table_info(growth)")}
    for _c, _t in (("revenue_yoy", "REAL"), ("roe", "REAL"),
                   ("gross_margin", "REAL"), ("source", "TEXT")):
        if _c not in _cols:
            store._conn.execute(f"ALTER TABLE growth ADD COLUMN {_c} {_t}")
    store._conn.commit()

    qs = quarters(a.start, a.end)
    if a.limit:
        qs = qs[: a.limit]
    print(f"季度 {len(qs)} 个: {qs[0]} ~ {qs[-1]}", flush=True)

    total = 0
    for q in qs:
        stat = f"{q[:4]}-{q[4:6]}-{q[6:]}"
        t0 = time.time()
        try:
            df = ak.stock_yjbb_em(date=q)
        except Exception as e:  # noqa: BLE001
            print(f"  {q}: 抓取失败 {type(e).__name__}: {str(e)[:70]}", flush=True)
            continue
        if df is None or df.empty:
            print(f"  {q}: 空", flush=True)
            continue

        def col(*names):
            for nm in names:
                if nm in df.columns:
                    return nm
            return None

        c_sym = col("股票代码")
        c_yoy = col("净利润-同比增长")
        c_rev = col("营业总收入-同比增长")
        c_roe = col("净资产收益率")
        c_gm = col("销售毛利率")
        c_pub = col("最新公告日期")
        if not c_sym or not c_yoy:
            print(f"  {q}: 缺关键列（{c_sym=} {c_yoy=}）", flush=True)
            continue

        rows = []
        for _, r in df.iterrows():
            try:
                sym = str(r[c_sym]).strip().zfill(6)
            except Exception:  # noqa: BLE001
                continue
            if not sym.isdigit():
                continue

            def num(c):
                if not c:
                    return None
                try:
                    v = float(r[c])
                except (TypeError, ValueError):
                    return None
                return v if pd.notna(v) else None

            pub = None
            if c_pub:
                try:
                    pub = str(r[c_pub])[:10]
                except Exception:  # noqa: BLE001
                    pub = None
            rows.append((sym, stat, pub or stat, num(c_yoy), num(c_rev),
                         num(c_roe), num(c_gm), "em_yjbb"))
        # 老库 growth.net_profit_yoy 是 NOT NULL → 无该值的行跳过（因子只需要它）
        rows = [r for r in rows if r[3] is not None]
        if rows:
            store._conn.executemany(
                "INSERT OR REPLACE INTO growth(symbol, stat_date, pub_date, "
                "net_profit_yoy, revenue_yoy, roe, gross_margin, source) "
                "VALUES(?,?,?,?,?,?,?,?)", rows)
            store._conn.commit()
        total += len(rows)
        print(f"  {q}: {len(rows):,} 行  {time.time() - t0:.1f}s", flush=True)

    n = store.query_one("SELECT COUNT(*) n FROM growth")["n"]
    ns = store.query_one("SELECT COUNT(DISTINCT symbol) n FROM growth")["n"]
    rng = store.query_one("SELECT MIN(stat_date) a, MAX(stat_date) b FROM growth")
    nn = store.query_one(
        "SELECT COUNT(*) n FROM growth WHERE net_profit_yoy IS NOT NULL")["n"]
    print(f"\n表 growth: {n:,} 行 / {ns:,} 只  报告期 {rng['a']} ~ {rng['b']}")
    print(f"  净利润同比非空 {nn:,}（{nn / max(n, 1):.1%}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
