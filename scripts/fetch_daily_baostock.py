"""用 baostock 全市场回填日线（多进程，每进程独立连接，前复权）。

用途：东财被校园网封锁 + 腾讯 K 线被 WAF 限流的场景下回填历史日线。
运行：python scripts/fetch_daily_baostock.py [--workers 6] [--start 2023-01-01]
"""

from __future__ import annotations

import logging
import pathlib
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from aiq.common.constants import price_limit_ratio  # noqa: E402
from aiq.config import load_config  # noqa: E402
from aiq.data.provider import DataProvider  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402
from aiq.ml import registry  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# P2-4 缺口（2026-10-25 审查）：必须带 `tradestatus` 才能判定停牌。
# 旧实现 `"suspended": 0` 是**硬编码**——存储层虽已改成 COALESCE 保护"未提供"，
# 但这里显式给了 0，等于每次重跑都把真停牌标记清零。
FIELDS = "date,open,high,low,close,volume,amount,turn,pctChg,tradestatus"
FIELDS_RAW = "date,close"   # 不复权收盘价（用于真实涨跌停价）


def _bs_code(symbol: str) -> str:
    return ("sh." if symbol.startswith("6") else "sz.") + symbol


def _worker(args: tuple[list[str], str, str, str, set[str]]) -> list[dict]:
    """每个子进程独立 baostock 登录，抓取一批股票日线。

    主数据用前复权（特征平滑）；涨跌停价用不复权收盘价计算——
    前复权价 ≠ 真实价，按复权价算涨跌停判定必错（P0-4）。
    """
    symbols, start, end, data_version, st_symbols = args
    import baostock as bs
    lg = bs.login()
    out: list[dict] = []
    try:
        for sym in symbols:
            rs = bs.query_history_k_data_plus(
                _bs_code(sym), FIELDS, start_date=start, end_date=end,
                frequency="d", adjustflag="2")
            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
            if not rows:
                continue
            raw_close: dict[str, float] = {}
            rs2 = bs.query_history_k_data_plus(
                _bs_code(sym), FIELDS_RAW, start_date=start, end_date=end,
                frequency="d", adjustflag="3")
            while rs2.error_code == "0" and rs2.next():
                r = rs2.get_row_data()
                try:
                    raw_close[r[0]] = float(r[1])
                except ValueError:
                    pass
            ratio = price_limit_ratio(sym, is_st=sym in st_symbols)
            prev_raw_adj = None
            prev_raw = None
            for r in rows:
                close = float(r[4])
                # 真实昨收（不复权）；缺失时退回前复权价（除权日边缘，影响有限）
                prev_close = prev_raw if prev_raw is not None else prev_raw_adj
                out.append({
                    "symbol": sym, "trade_date": r[0],
                    "open": float(r[1]), "high": float(r[2]), "low": float(r[3]),
                    "close": close,
                    "volume": float(r[5]) if r[5] else 0.0,
                    "amount": float(r[6]) if r[6] else None,
                    "limit_up": round(prev_close * (1 + ratio), 2) if prev_close else None,
                    "limit_down": round(prev_close * (1 - ratio), 2) if prev_close else None,
                    # baostock tradestatus: "0"=停牌, "1"=正常交易（权威字段）
                    "suspended": (None if len(r) <= 9 or r[9] == ""
                                  else (1 if str(r[9]) == "0" else 0)),
                })
                prev_raw_adj = close
                if r[0] in raw_close:
                    prev_raw = raw_close[r[0]]
    finally:
        bs.logout()
    return out


def backfill(store: SqliteStore, symbols: list[str], data_version: str,
             start: str, workers: int = 6) -> int:
    end = time.strftime("%Y-%m-%d")
    st_symbols = {r["symbol"] for r in store.query(
        "SELECT symbol FROM instrument WHERE name LIKE '%ST%'")}
    chunk = max(1, len(symbols) // (workers * 4))
    chunks = [symbols[i:i + chunk] for i in range(0, len(symbols), chunk)]
    total = 0
    t0 = time.time()
    with Pool(processes=workers) as pool:
        for i, batch in enumerate(pool.imap_unordered(
                _worker, [(c, start, end, data_version, st_symbols) for c in chunks])):
            if batch:
                store.upsert_bars(batch, data_version, source="baostock")
                total += len(batch)
            if (i + 1) % 20 == 0 or (i + 1) == len(chunks):
                logger.info("进度 %d/%d 批, 累计 %d 条, 已用 %.0fs",
                            i + 1, len(chunks), total, time.time() - t0)
    return total


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    # 见 docs/FETCH_POLICY.md：baostock 官方规则「不能并发连接访问」——
    # 原默认多并发属潜伏违规（2026-10-25 实测 8 并发 2 分钟内被封禁）。
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--limit", type=int, default=0, help="只抓前 N 只（调试用）")
    args = parser.parse_args()

    cfg = load_config()
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    provider = DataProvider()
    codes = provider.all_symbols()
    if args.limit:
        codes = codes[:args.limit]
    logger.info("股票数 %d, 窗口 %s 起", len(codes), args.start)
    n = backfill(store, codes, registry.current_data_version(), args.start, args.workers)
    logger.info("回填完成: %d 条", n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
