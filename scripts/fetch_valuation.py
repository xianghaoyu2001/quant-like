"""全市场逐日估值抓取/回补（多源，断点续传）。

数据源
------
- `baostock`（默认，**首选**）：`peTTM / pbMRQ / psTTM / turn`，独立 TCP 通道，
  不受东财站点封锁/HTTP 限流影响，实测可覆盖到最近交易日（2026-10-22）。
  单只 25 日窗口约 0.2s，全市场顺序约 15~20 分钟。**不支持北交所**（920/83x/87x）。
- `baidu`（akshare `stock_zh_valuation_baidu`）：只给 pe_ttm/pb_mrq，粒度偏粗
  （半月频），东财封锁期间常整体失败 —— 保留作备份源。
- `--turnover`（新浪日线）：只补换手率 + 流通市值（close × outstanding_share），
  与估值模式共用 `daily_valuation` 但填不同列。

写入语义
--------
`SqliteStore.upsert_valuation` 用 `COALESCE` 合并：不同源/不同模式填不同列，
互不擦除。新行 `market_cap` 留空由 `--turnover` 或每日快照补。

用法::

    # 把缺口补到最新交易日（自动探测起点）
    python scripts/fetch_valuation.py --source baostock
    # 指定窗口 / 只跑部分股票
    python scripts/fetch_valuation.py --source baostock --start 2026-09-25 --end 2026-10-22
    python scripts/fetch_valuation.py --source baostock --limit 50
    # 换手率+流通市值（新浪）
    python scripts/fetch_valuation.py --turnover --start 2021-07-01
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from concurrent.futures import ThreadPoolExecutor, as_completed  # noqa: E402

import pandas as pd  # noqa: E402

from aiq.config import load_config  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402
from aiq.ml import registry  # noqa: E402

from aiq.data.valuation import fetch_valuation_akshare  # noqa: E402  # 单一实现（调度回补共用）


def fetch_turnover_sina(symbol: str, start: str, end: str) -> pd.DataFrame:
    """新浪日线接口 → 换手率 + 流通市值（close × outstanding_share）。

    P（2026-08-13 补数据）：换手率单因子 IC -0.072（已测最强之一），
    outstanding_share 可反推流通市值（补 fundamental.market_cap 全 NULL 的缺口）。
    返回 DataFrame(symbol, trade_date, turnover_rate, market_cap)。
    """
    import akshare as ak
    code = ("sh" if symbol.startswith("6") else "sz") + symbol
    df = ak.stock_zh_a_daily(symbol=code, start_date=start.replace("-", ""),
                             end_date=end.replace("-", ""), adjust="")
    if df is None or df.empty:
        return pd.DataFrame()
    n = len(df)
    # 一次性构造（避免对空 DataFrame 先赋标量再赋 Series 导致 symbol 列全 NaN）
    out = pd.DataFrame({
        "symbol": [symbol] * n,
        "trade_date": pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").to_numpy(),
        "turnover_rate": pd.to_numeric(df.get("turnover"), errors="coerce").to_numpy(),
    })
    # 流通市值 = 收盘价 × 流通股本（outstanding_share 单位：股）
    close = pd.to_numeric(df.get("close"), errors="coerce")
    shares = pd.to_numeric(df.get("outstanding_share"), errors="coerce")
    out["market_cap"] = (close * shares).where(shares.notna()).to_numpy()
    return out[(out["trade_date"] >= start) & (out["trade_date"] <= end)]


# ---------------------------------------------------------------------------
# 缺口探测
# ---------------------------------------------------------------------------
def last_covered_trading_date(store: SqliteStore, dv: str) -> str | None:
    """`daily_valuation` 里 pe_ttm 非空、且确实是交易日（daily_bar 有该日）的最大日期。

    P（2026-10-23 A 审计 P0-3）：原实现取 `MAX(trade_date)`，会把**非交易日的幻影行**
    （历史遗留 632 个日历日）当成"已覆盖"，从而把起点算错。这里两步走：
      1) 取 pe_ttm 非空的最大日期（可能落在周末幻影行上）；
      2) 退到不晚于它的最近交易日（`MAX(trade_date)` 走 min/max 优化，很快）。
    注意**不要**写成 `trade_date IN (SELECT trade_date FROM daily_bar)` —— 实测该
    写法在 654 万行 daily_valuation 上退化到 7.8 秒（daily_bar 无 trade_date 索引）。
    """
    row = store.query_one(
        "SELECT MAX(trade_date) AS mx FROM daily_valuation WHERE data_version=? "
        "AND pe_ttm IS NOT NULL", (dv,))
    mx = (row or {}).get("mx")
    if not mx:
        return None
    r2 = store.query_one(
        "SELECT MAX(trade_date) AS d FROM daily_bar WHERE trade_date<=?", (mx,))
    return (r2 or {}).get("d") or mx


def first_incomplete_trading_date(store: SqliteStore, dv: str, end: str,
                                  n_symbols: int, tail: int = 40,
                                  min_cov: float = 0.8) -> str | None:
    """近端尾部窗口里**第一个覆盖率不足**的交易日（缺口探测的正确判据）。

    不能用"最大已覆盖日期 + 1 天"：只要有一只股票补到了最新日，`MAX` 就跳到最后，
    其余 5,000 只的缺口会被永久跳过（2026-10-23 实测踩到：单跑 3 只后自动起点
    变成"无缺口"）。这里按日统计 pe_ttm 覆盖数，低于 `min_cov × 股票数` 即视为缺口。
    """
    tail_dates = [r["trade_date"] for r in store.query(
        "SELECT DISTINCT trade_date FROM daily_bar WHERE trade_date<=? "
        "ORDER BY trade_date DESC LIMIT ?", (end, tail))]
    tail_dates.sort()
    if not tail_dates:
        return None
    cov = {r["trade_date"]: int(r["n"]) for r in store.query(
        "SELECT trade_date, COUNT(*) AS n FROM daily_valuation WHERE data_version=? "
        "AND pe_ttm IS NOT NULL AND trade_date>=? GROUP BY trade_date",
        (dv, tail_dates[0]))}
    need = max(1, int(n_symbols * min_cov))
    for d in tail_dates:
        if cov.get(d, 0) < need:
            return d
    return None


def trading_dates(store: SqliteStore, start: str, end: str) -> list[str]:
    return [r["trade_date"] for r in store.query(
        "SELECT DISTINCT trade_date FROM daily_bar WHERE trade_date>=? AND trade_date<=? "
        "ORDER BY trade_date", (start, end))]


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("baostock", "baidu"), default="baostock")
    parser.add_argument("--start", default="", help="起始日；空=自动探测缺口起点")
    parser.add_argument("--end", default="", help="结束日；空=库内最新交易日")
    # 见 docs/FETCH_POLICY.md：baostock 官方明文"不能并发连接访问"。
    # 本脚本原默认 3 并发（ThreadPoolExecutor）属于潜伏违规——实测 8 并发 2 分钟内
    # 即被封（10-25），3 并发也会累积风险。默认改为 1（串行）。
    parser.add_argument("--workers", type=int, default=1,
                        help="并发线程（baostock 内部串行化，>1 仅掩盖网络等待）")
    parser.add_argument("--symbols", default="", help="逗号分隔；空=全市场")
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 只（调试/灰度）")
    parser.add_argument("--turnover", action="store_true",
                        help="抓换手率+流通市值（新浪日线接口，慢）；默认抓估值")
    parser.add_argument("--allow-skip-covered", action="store_true",
                        help="跳过窗口内已有 pe_ttm 的 symbol（默认按窗口全量重写，幂等）")
    args = parser.parse_args()

    cfg = load_config()
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = registry.current_data_version()

    end = (args.end or (store.query_one(
        "SELECT MAX(trade_date) AS mx FROM daily_bar") or {}).get("mx")
        or time.strftime("%Y-%m-%d"))
    if args.start:
        start = args.start
    else:
        n_syms = (store.query_one(
            "SELECT COUNT(*) AS n FROM instrument WHERE status='active'") or {}).get("n", 0)
        if args.turnover:
            start = "2021-07-01"
        else:
            start = (first_incomplete_trading_date(store, dv, end, int(n_syms))
                     or last_covered_trading_date(store, dv) or "2021-07-01")
    dates = trading_dates(store, start, end)
    if not dates:
        print(f"窗口 {start}~{end} 内无交易日，无需补数")
        return 0

    if args.symbols:
        symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    else:
        symbols = [r["symbol"] for r in store.query(
            "SELECT symbol FROM instrument WHERE status='active' ORDER BY symbol")]

    skipped_bse: list[str] = []
    if args.source == "baostock" and not args.turnover:
        from aiq.data.baostock_client import supports_symbol
        skipped_bse = [s for s in symbols if not supports_symbol(s)]
        symbols = [s for s in symbols if supports_symbol(s)]

    if args.allow_skip_covered:
        col = "market_cap" if args.turnover else "pe_ttm"
        covered = {r["symbol"] for r in store.query(
            f"SELECT DISTINCT symbol FROM daily_valuation WHERE data_version=? "
            f"AND {col} IS NOT NULL AND trade_date>=?", (dv, dates[0]))}
        symbols = [s for s in symbols if s not in covered]
    if args.limit:
        symbols = symbols[:args.limit]

    mode = "换手率+市值(新浪)" if args.turnover else f"估值({args.source})"
    print(f"{mode}：{len(symbols)} 只 × {len(dates)} 个交易日（{dates[0]} ~ {dates[-1]}），"
          f"{args.workers} 线程"
          + (f"；北交所跳过 {len(skipped_bse)} 只（baostock 不支持 sh./sz. 之外代码）"
             if skipped_bse else ""))

    def _fetch(sym: str) -> pd.DataFrame:
        if args.turnover:
            return fetch_turnover_sina(sym, dates[0], dates[-1])
        if args.source == "baostock":
            from aiq.data.baostock_client import fetch_valuation as bs_val
            from aiq.data.valuation import to_db_turnover_units
            # A1（2026-10-27 t1 数据审计 P0-1）：baostock 的 turn 是**百分数**
            # （0.79 = 0.79%），而 daily_valuation.turnover_rate 是**小数**
            # （0.0079）。旧实现把 turn 原样写库 → 实盘 f_turnover 与训练差
            # 100 倍（被 scaler+clip 压成常数，top-2 特征失效，藏了 70 天）。
            # 统一在 aiq.data.valuation.to_db_turnover_units 换算（唯一实现点）。
            return to_db_turnover_units(bs_val(sym, dates[0], dates[-1]), "baostock")
        return fetch_valuation_akshare(sym, dates[0], dates[-1])

    done = failed = 0
    total_rows = 0
    failures: list[str] = []
    t0 = time.time()

    def _one(sym: str) -> int:
        for attempt in range(3):
            try:
                v = _fetch(sym)
                if v is None or v.empty:
                    return 0
                # 只保留窗口内的交易日行（防源返回非交易日/窗口外行 —— P0-3 幻影行根因）
                v = v[v["trade_date"].isin(dates)]
                if v.empty:
                    return 0
                rows = v.where(v.notna(), None).to_dict("records")
                store.upsert_valuation(rows, dv)
                return len(rows)
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    failures.append(f"{sym}:{repr(e)[:60]}")
                    return 0
                time.sleep(1 + attempt)
        return 0

    if max(1, args.workers) > 1:
        print(f"⚠️  workers={args.workers} 违反 baostock '不能并发连接' 官方规则"
              f"（docs/FETCH_POLICY.md）。实测 8 并发 2 分钟内被封禁。建议 --workers 1。",
              flush=True)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futures = {ex.submit(_one, sym): sym for sym in symbols}
        for fut in as_completed(futures):
            n = fut.result()
            if n:
                total_rows += n
                done += 1
            else:
                failed += 1
            if (done + failed) % 200 == 0:
                print(f"进度 {done + failed}/{len(symbols)}，成功 {done} 只 / {total_rows} 行"
                      f"（{time.time() - t0:.0f}s）", flush=True)

    print(f"完成：成功 {done} 只 / {total_rows} 行，空/失败 {failed} 只"
          f"（{time.time() - t0:.0f}s）")
    if failures[:10]:
        print("失败样例:", failures[:10])

    row = store.query_one(
        "SELECT MAX(trade_date) AS mx, SUM(pe_ttm IS NOT NULL) pe FROM daily_valuation "
        "WHERE data_version=?", (dv,))
    print(f"daily_valuation 现状：MAX(trade_date)={row['mx']}，pe_ttm 非空 {row['pe']} 行")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
