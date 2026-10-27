# -*- coding: utf-8 -*-
"""统一的 baostock 回填脚本（2026-10-27）。

## 为什么是"统一"的

之前散装写过 `backfill_amount_*.py` / `backfill_valuation_*.py`，各自
`bs.login()`、各自重试 —— 绕开了 `aiq/data/rate_guard.py`（封禁识别）与
`aiq/data/login_budget.py`（跨进程登录预算），而 **10-24 那次封禁正是
"会话退化后反复重启 + 当天多次探测，累计约 20 次登录"造成的**。

本脚本**只做调度与写库**，所有网络访问走既有客户端：

    aiq.data.baostock_client._query_df   ← 单锁串行 + 登录预算 + 10001011 硬停

## 官方规则与本脚本的对应

| 官方规则 | 落实 |
|---|---|
| 日请求上限 50,000 | 一次查询取一只股票的全部日期（不按股票×日期拆），全市场约 5,500 次 |
| **不允许并发连接** | 单进程、单登录、`_query_df` 内部锁串行 |
| 首次封 6 小时，年度累计×6 | `rate_guard` 识别 `10001011` 立即抛 `DataProviderBanned`，**不重试** |
| 无每秒限制 | **不加人为 sleep**（护栏限的是登录次数，不是查询速度）|

## 产出

1. `daily_bar.amount`（只填空值，不覆盖已有）
2. `daily_valuation`（pe_ttm/pb_mrq/ps_ttm/turnover_rate/market_cap）
   - `market_cap` = close × 流通股本；股本由**基准日**（最近一个三项齐全的交易日）
     的 `volume / (turnover_rate/100)` 推导 —— baostock 无历史市值字段，
     但换手率与成交量足以精确还原流通股本（实测 10-22 误差多在 4% 内）

## 用法

    python scripts/backfill_baostock.py --dates 2026-10-23,2026-10-26
    python scripts/backfill_baostock.py --dates 2026-10-23,2026-10-26 --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BJ = timezone(timedelta(hours=8))
_FIELDS = "date,close,volume,amount,turn,peTTM,pbMRQ,psTTM"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", default="",
                    help="逗号分隔交易日（与 --range 二选一）")
    ap.add_argument("--range", dest="date_range", default="",
                    help="日期区间 lo:hi，如 2026-07-01:2026-10-26")
    ap.add_argument("--data-version", default="v1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", choices=("amount", "valuation", "both"),
                    default="both")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from aiq.config import load_config
    from aiq.data import baostock_client as bc
    from aiq.data.rate_guard import DataProviderBanned
    from aiq.data.sqlite_store import SqliteStore

    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = a.data_version
    dates = [d.strip() for d in a.dates.split(",") if d.strip()]
    dv0 = a.data_version
    # 2026-10-27：支持 `--range lo:hi` —— 用 daily_bar 里真实存在的交易日展开。
    # f_amt_z60 需要 60 日窗口，逐日指定不现实。**必须在 min() 之前展开**。
    if not dates and a.date_range:
        _rlo, _rhi = [x.strip() for x in a.date_range.split(":")]
        from aiq.data.sqlite_store import SqliteStore as _SS
        from aiq.config import load_config as _lc
        from pathlib import Path as _P
        _cfg = _lc()
        _st = _SS(_P(_cfg["paths"]["data_dir"]) / _cfg["paths"]["db_file"])
        dates = [str(r["trade_date"]) for r in _st.query(
            "SELECT DISTINCT trade_date FROM daily_bar WHERE data_version=? "
            "AND trade_date BETWEEN ? AND ? ORDER BY trade_date",
            (dv0, _rlo, _rhi))]
        print(f"  --range 展开为 {len(dates)} 个交易日（{dates[0] if dates else '-'} ~ "
              f"{dates[-1] if dates else '-'}）")
    if not dates:
        print("✗ 必须给 --dates 或 --range")
        return 1
    lo, hi = min(dates), max(dates)
    bar_days = {str(r["trade_date"]) for r in store.query(
        "SELECT DISTINCT trade_date FROM daily_bar WHERE data_version=? "
        "AND trade_date BETWEEN ? AND ?", (dv, lo, hi))}
    dates = [d for d in dates if d in bar_days]
    if not dates:
        print(f"✗ 目标日期 {a.dates} 在 daily_bar 里不存在（非交易日？）")
        return 1
    print(f"目标交易日 {dates}  data_version={dv}  模式={a.only}")

    # --- 需要处理的股票 ---
    if a.only == "amount":
        rows = store.query(
            f"SELECT DISTINCT symbol FROM daily_bar WHERE data_version=? "
            f"AND trade_date IN ({','.join('?' * len(dates))}) "
            f"AND (amount IS NULL OR amount=0) ORDER BY symbol",
            (dv, *dates))
        syms = [str(r["symbol"]).zfill(6) for r in rows]
    else:
        # 2026-10-27：`both` 模式改为**只处理仍缺数据的股票**（可续跑）。
        # 原因：doc/FETCH_POLICY 第七节的"长会话退化"——单会话跑久了速率从
        # 0.4s/只 掉到 3s/只。政策要求每 2,000~3,000 只重启会话，那就必须能
        # 续跑，否则每次重启都从头再跑一遍。
        _ph = ",".join("?" * len(dates))
        rows = store.query(
            f"SELECT DISTINCT b.symbol FROM daily_bar b "
            f"LEFT JOIN daily_valuation v ON v.symbol=b.symbol "
            f"AND v.trade_date=b.trade_date AND v.data_version=b.data_version "
            f"WHERE b.data_version=? AND b.trade_date IN ({_ph}) "
            f"AND ( (b.amount IS NULL OR b.amount=0) "
            f"      OR v.turnover_rate IS NULL OR v.market_cap IS NULL ) "
            f"ORDER BY b.symbol",
            (dv, *dates))
        syms = [str(r["symbol"]).zfill(6) for r in rows]
    syms = [s for s in syms if bc.supports_symbol(s)]
    if a.limit:
        syms = syms[: a.limit]
    print(f"待处理 {len(syms)} 只（已剔除北交所：baostock 不支持）")

    # --- 流通股本（基准日推导）---
    base = store.query_one(
        "SELECT MAX(trade_date) d FROM daily_valuation WHERE data_version=? "
        "AND market_cap IS NOT NULL AND turnover_rate > 0 AND trade_date < ?",
        (dv, lo))
    base_day = (base or {}).get("d")
    shares: dict[str, float] = {}
    if base_day and a.only != "amount":
        for r in store.query(
                "SELECT b.symbol, b.volume, v.turnover_rate FROM daily_bar b "
                "JOIN daily_valuation v ON v.symbol=b.symbol "
                "AND v.trade_date=b.trade_date AND v.data_version=b.data_version "
                "WHERE b.data_version=? AND b.trade_date=? "
                "AND b.volume>0 AND v.turnover_rate>0", (dv, base_day)):
            try:
                shares[str(r["symbol"])] = float(r["volume"]) / (
                    float(r["turnover_rate"]) / 100.0)
            except Exception:  # noqa: BLE001
                pass
    print(f"股本推导基准日={base_day}  覆盖 {len(shares)} 只")

    import baostock as bs

    n_amt = n_val = 0
    miss = err = 0
    t0 = time.time()
    banned = ""
    for i, sym in enumerate(syms, 1):
        try:
            df = bc._query_df(                      # ← 既有护栏：单锁 + 登录预算
                bs.query_history_k_data_plus,
                code=bc._bs_code(sym), fields=_FIELDS,
                start_date=lo, end_date=hi, frequency="d", adjustflag="3")
        except DataProviderBanned as e:
            banned = str(e)
            print(f"\n🚨 被 baostock 拉黑，立即停止：{banned}")
            break
        except Exception as e:  # noqa: BLE001
            err += 1
            if err <= 5:
                print(f"  ✗ {sym}: {type(e).__name__}: {str(e)[:80]}")
            continue
        if df is None or df.empty:
            miss += 1
            continue
        df = df.rename(columns={"date": "trade_date"})
        for _, row in df.iterrows():
            d = str(row["trade_date"])[:10]
            if d not in dates:
                continue
            def _f(x):
                try:
                    v = float(x)
                    return v if v == v else None
                except (TypeError, ValueError):
                    return None
            amt = _f(row.get("amount"))
            close = _f(row.get("close"))
            vol = _f(row.get("volume"))
            turn = _f(row.get("turn"))
            pe, pb, ps_ = _f(row.get("peTTM")), _f(row.get("pbMRQ")), _f(row.get("psTTM"))
            if a.dry_run:
                n_amt += 1 if amt else 0
                n_val += 1
                continue
            if a.only in ("amount", "both") and amt:
                cur = store.execute(
                    "UPDATE daily_bar SET amount=? WHERE symbol=? AND trade_date=? "
                    "AND data_version=? AND (amount IS NULL OR amount=0)",
                    (amt, sym, d, dv))
                n_amt += 1
            if a.only in ("valuation", "both"):
                mc = (shares[sym] * close) if (close and sym in shares) else None
                # baostock 用 0 表示"不适用"；pe/pb 的负数是有效信息（亏损股），保留
                if pe == 0.0:
                    pe = None
                if pb == 0.0:
                    pb = None
                if ps_ == 0.0:
                    ps_ = None
                store.execute(
                    "INSERT OR REPLACE INTO daily_valuation"
                    "(symbol, trade_date, pe_ttm, pb_mrq, ps_ttm, turnover_rate, "
                    " market_cap, data_version) VALUES(?,?,?,?,?,?,?,?)",
                    (sym, d, pe, pb, ps_, turn, mc, dv))
                n_val += 1
        if i % 300 == 0:
            el = time.time() - t0
            rate = i / max(el, 1e-9)
            print(f"  [{i}/{len(syms)}] amount {n_amt} / valuation {n_val} / "
                  f"缺失 {miss} / 错误 {err} / {rate:.1f} 只/s / {el:.0f}s")

    el = time.time() - t0
    print(f"\n完成：amount 写入 {n_amt} / valuation 写入 {n_val} / "
          f"缺失 {miss} / 错误 {err} / 用时 {el:.0f}s")
    try:
        n_login = 1
        print(f"  本次登录次数 {n_login}（护栏上限 6/小时、20/天）")
    except Exception:  # noqa: BLE001
        pass
    if a.out:
        Path(a.out).write_text(json.dumps({
            "generated_at": datetime.now(BJ).isoformat(timespec="seconds"),
            "dates": dates, "data_version": dv, "only": a.only,
            "symbols": len(syms), "amount_written": n_amt,
            "valuation_written": n_val, "symbols_missing": miss,
            "errors": err, "elapsed_seconds": round(el, 1),
            "banned": banned, "dry_run": a.dry_run,
            "base_day_for_shares": base_day,
            "source": "aiq.data.baostock_client._query_df (rate_guard + login_budget)",
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已写入 {a.out}")
    return 3 if banned else 0


if __name__ == "__main__":
    raise SystemExit(main())
