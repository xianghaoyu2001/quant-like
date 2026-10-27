#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把服务器导出的 baostock 日线段数据写进生产库（amount + daily_valuation）。

背景（2026-10-27 夜间）：生产库 2026-10-26 amount 缺 4,491/5,527、2026-10-27 全缺
5,524；daily_valuation 2026-10-27 仅 12 行。本机无法直连 baostock，服务器可以 →
在服务器用生产同款护栏抓 CSV（scripts/fetch_baostock_days.py），拉回本地后由本脚本写库。

口径：
- daily_bar.amount 只**填空值**（不覆盖已有）
- daily_valuation.turnover_rate 存**小数**（baostock turn 是百分数 → /100，
  与 aiq/data/valuation.to_db_turnover_units 一致，防 A1 那类 100 倍事故复发）
- market_cap = close × 流通股本；股本 = 基准日 volume / 基准日 turnover_rate（小数）
  与 scripts/backfill_baostock.py 的推导一致
- 只写 data_version 指定的版本（默认 v1）

用法：
    python scripts/apply_baostock_days.py --csv E:/西西弗斯/lab/bs_days.csv --dry-run
    python scripts/apply_baostock_days.py --csv E:/西西弗斯/lab/bs_days.csv --apply
"""
from __future__ import annotations

import argparse
import csv
import io
import sqlite3
import sys
from pathlib import Path

DB_DEFAULT = r"E:/aiq-portable/data/aiq.db"


def main(argv: list[str]) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--db", default=DB_DEFAULT)
    ap.add_argument("--data-version", default="v1")
    ap.add_argument("--dates", default="2026-10-26,2026-10-27")
    ap.add_argument("--apply", action="store_true", help="真正写库（默认 dry-run）")
    a = ap.parse_args(argv[1:])

    dates = [d.strip() for d in a.dates.split(",") if d.strip()]
    dv = a.data_version
    rows = []
    with io.open(a.csv, encoding="utf-8") as f:
        for d in csv.DictReader(f):
            if str(d.get("trade_date", ""))[:10] not in dates:
                continue
            rows.append(d)
    print(f"CSV 命中 {len(rows)} 行（日期 {dates}）")
    if not rows:
        return 1

    con = sqlite3.connect(a.db if a.apply else f"file:{a.db}?mode=ro", uri=not a.apply)
    con.row_factory = sqlite3.Row

    # --- 流通股本（基准日推导，与 backfill_baostock.py 同口径）---
    base = con.execute(
        "SELECT MAX(trade_date) d FROM daily_valuation WHERE data_version=? AND market_cap IS NOT NULL "
        "AND turnover_rate > 0 AND trade_date < ?", (dv, min(dates))).fetchone()
    base_day = base["d"] if base else None
    shares: dict[str, float] = {}
    if base_day:
        for r in con.execute(
                "SELECT b.symbol, b.volume, v.turnover_rate FROM daily_bar b "
                "JOIN daily_valuation v ON v.symbol=b.symbol AND v.trade_date=b.trade_date "
                "AND v.data_version=b.data_version "
                "WHERE b.data_version=? AND b.trade_date=? AND b.volume>0 AND v.turnover_rate>0",
                (dv, base_day)):
            try:
                shares[str(r["symbol"]).zfill(6)] = float(r["volume"]) / float(r["turnover_rate"])
            except Exception:  # noqa: BLE001
                pass
    print(f"股本推导基准日={base_day} 覆盖 {len(shares)} 只")

    n_amt = n_val_upd = n_val_ins = 0
    for d in rows:
        sym = str(d["symbol"]).zfill(6)

        def _f(k):
            try:
                v = float(d.get(k))
                return v if v == v else None
            except (TypeError, ValueError):
                return None

        amt = _f("amount")
        close = _f("close")
        turn = _f("turn")
        pe, pb, ps = _f("peTTM"), _f("pbMRQ"), _f("psTTM")
        date = str(d["trade_date"])[:10]

        # ① amount：只填空
        if amt is not None and amt > 0:
            cur = con.execute(
                "SELECT COUNT(*) c FROM daily_bar WHERE symbol=? AND trade_date=? AND data_version=? "
                "AND (amount IS NULL OR amount=0)", (sym, date, dv)).fetchone()["c"]
            if cur:
                n_amt += cur
                if a.apply:
                    con.execute(
                        "UPDATE daily_bar SET amount=? WHERE symbol=? AND trade_date=? "
                        "AND data_version=? AND (amount IS NULL OR amount=0)",
                        (amt, sym, date, dv))

        # ② valuation（turnover 百分数→小数；market_cap 用推导股本）
        if turn is None and pe is None and pb is None:
            continue
        turn_dec = (turn / 100.0) if turn is not None else None
        mcap = (close * shares[sym]) if (close is not None and sym in shares) else None
        ex = con.execute(
            "SELECT pe_ttm, pb_mrq, ps_ttm, turnover_rate, market_cap FROM daily_valuation "
            "WHERE symbol=? AND trade_date=? AND data_version=?", (sym, date, dv)).fetchone()
        if ex is None:
            n_val_ins += 1
            if a.apply:
                con.execute(
                    "INSERT OR REPLACE INTO daily_valuation(symbol, trade_date, pe_ttm, pb_mrq, "
                    "ps_ttm, turnover_rate, market_cap, data_version) VALUES(?,?,?,?,?,?,?,?)",
                    (sym, date, pe, pb, ps, turn_dec, mcap, dv))
        else:
            _new = (
                pe if ex["pe_ttm"] is None else ex["pe_ttm"],
                pb if ex["pb_mrq"] is None else ex["pb_mrq"],
                ps if ex["ps_ttm"] is None else ex["ps_ttm"],
                turn_dec if ex["turnover_rate"] is None else ex["turnover_rate"],
                mcap if ex["market_cap"] is None else ex["market_cap"],
            )
            if _new != (ex["pe_ttm"], ex["pb_mrq"], ex["ps_ttm"],
                        ex["turnover_rate"], ex["market_cap"]):
                n_val_upd += 1
                if a.apply:
                    con.execute(
                        "UPDATE daily_valuation SET pe_ttm=?, pb_mrq=?, ps_ttm=?, turnover_rate=?, "
                        "market_cap=? WHERE symbol=? AND trade_date=? AND data_version=?",
                        (*_new, sym, date, dv))

    if a.apply:
        con.commit()
    print(f"{'APPLIED' if a.apply else 'DRY-RUN'}：amount 待补 {n_amt} 行；"
          f"valuation 更新 {n_val_upd} / 新增 {n_val_ins}")
    if a.apply:
        for date in dates:
            na = con.execute("SELECT COUNT(*) c FROM daily_bar WHERE trade_date=? AND data_version=? "
                             "AND (amount IS NULL OR amount=0)", (date, dv)).fetchone()["c"]
            nv = con.execute("SELECT COUNT(*) c FROM daily_valuation WHERE trade_date=? AND data_version=? "
                             "AND turnover_rate IS NOT NULL AND market_cap IS NOT NULL",
                             (date, dv)).fetchone()["c"]
            print(f"  校验 {date}: amount 仍缺 {na} 行；valuation 完整 {nv} 行")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
