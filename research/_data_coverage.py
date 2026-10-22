# -*- coding: utf-8 -*-
"""数据覆盖度检查（只读）。用法：
    python research/_data_coverage.py [--db PATH] [--since YYYY-MM-DD]

检查项：
  1. daily_bar 逐日行数（找断档/半日）
  2. 各板块每日覆盖
  3. 最近 N 个交易日的 source 分布（复权基一致性）
  4. 关键表的新鲜度（daily_valuation / fund_flow_daily / limit_up_pool /
     commodity_daily / news / realtime_snapshot）
  5. 估值表非交易日幻影行占比（审计 A P0-3）
"""
from __future__ import annotations

import argparse
import sqlite3
import sys

import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=r"E:\aiq-portable\data\aiq.db")
    ap.add_argument("--since", default="2026-09-25")
    args = ap.parse_args()

    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", "replace")
    print(f"DB: {args.db}\n")

    print(f"== daily_bar 逐日行数（>= {args.since}）")
    q = pd.read_sql(
        "SELECT trade_date, COUNT(*) n FROM daily_bar WHERE trade_date>=? "
        "GROUP BY trade_date ORDER BY trade_date", con, params=(args.since,))
    print(q.to_string(index=False))

    print("\n== 各板块在最新交易日的覆盖")
    mx = con.execute("SELECT MAX(trade_date) FROM daily_bar").fetchone()[0]
    groups = {"STAR(688/689)": ("688", "689"),
              "ChiNext(300/301)": ("300", "301"),
              "SH-Main(600/601/603/605)": ("600", "601", "603", "605"),
              "SZ-Main(000/001/002/003)": ("000", "001", "002", "003"),
              "BSE(920)": ("920",)}
    for label, prefixes in groups.items():
        like = " OR ".join(["symbol LIKE ?" for _ in prefixes])
        params = tuple(p + "%" for p in prefixes) + (mx,)
        n = con.execute(f"SELECT COUNT(*) FROM daily_bar WHERE ({like}) AND trade_date=?",
                        params).fetchone()[0]
        print(f"  {label:26s} {n}")
    print(f"  （最新交易日 {mx}；沪深两市正常应 ~5500，单轨标定用）")

    print("\n== 最近窗口 source 分布（复权基一致性）")
    q = pd.read_sql(
        "SELECT trade_date, source, COUNT(*) n FROM daily_bar WHERE trade_date>=? "
        "GROUP BY trade_date, source ORDER BY trade_date", con, params=(args.since,))
    print(q.pivot(index="trade_date", columns="source", values="n").fillna(0)
          .astype(int).to_string())

    print("\n== 关键表新鲜度")
    checks = [("daily_bar", "trade_date"), ("daily_valuation", "trade_date"),
              ("fund_flow_daily", "trade_date"), ("limit_up_pool", "trade_date"),
              ("commodity_daily", "trade_date"), ("fundamental", "announce_date"),
              ("realtime_snapshot", "ts"), ("signal", "ts"),
              ("prediction", "date"), ("news", "publish_time")]
    for table, col in checks:
        try:
            lo, hi, n = con.execute(
                f'SELECT MIN("{col}"), MAX("{col}"), COUNT(*) FROM "{table}"').fetchone()
            print(f"  {table:20s} {str(lo)[:10]:10s} .. {str(hi)[:19]:19s}  n={n}")
        except Exception as e:  # noqa: BLE001
            print(f"  {table:20s} ERR {e}")

    print("\n== 估值表非交易日幻影行（审计 A P0-3）")
    try:
        q = pd.read_sql("SELECT DISTINCT trade_date FROM daily_valuation", con)
        d = pd.to_datetime(q["trade_date"], errors="coerce").dropna()
        phantom = d[d.dt.weekday >= 5]
        print(f"  估值日期数={len(d)}  其中周末行={len(phantom)} "
              f"（占比 {len(phantom)/max(len(d),1):.1%}）")
        if len(phantom):
            print("  最近 5 个周末幻影日:", [str(x)[:10] for x in phantom.sort_values().tail(5)])
    except Exception as e:  # noqa: BLE001
        print("  ERR", e)

    print("\n== 价格跳变归因（近期 |日收益|>21%，复权基混写嫌疑）")
    try:
        q = pd.read_sql(
            "SELECT symbol, trade_date, close, source FROM daily_bar "
            "WHERE trade_date>=? ORDER BY symbol, trade_date", con, params=(args.since,))
        q["close"] = pd.to_numeric(q["close"], errors="coerce")
        q["ret"] = q.groupby("symbol")["close"].pct_change()
        big = q[q["ret"].abs() > 0.21]
        print(f"  |日收益|>21% 的行数: {len(big)} / {len(q)}")
        if len(big):
            print(big.head(12)[["symbol", "trade_date", "close", "source", "ret"]]
                  .to_string(index=False))
    except Exception as e:  # noqa: BLE001
        print("  ERR", e)

    con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
