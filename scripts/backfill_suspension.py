"""回填停牌标记与涨跌停价（P0-3）。

历史 daily_bar 数据大部分来自腾讯/新浪路径，suspended 恒 0、
limit_up/limit_down 缺失。本脚本全量推导并回填：
  1. suspended=1：volume 为空或 <=0 且 open==close（无量同价 = 停牌）
  2. limit_up/limit_down：昨收×(1±板块幅度)，四舍五入两位
运行：python scripts/backfill_suspension.py [--dry-run]
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from aiq.config import load_config  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402
from aiq.ml import registry  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="只统计不写入")
    args = parser.parse_args()

    cfg = load_config()
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = registry.current_data_version()
    from aiq.common.constants import price_limit_ratio

    # 停牌：无量且开收同价
    susp_rows = store.query(
        "SELECT symbol, COUNT(*) AS n FROM daily_bar WHERE data_version=? "
        "AND (volume IS NULL OR volume<=0) AND open=close AND suspended=0 "
        "GROUP BY symbol", (dv,))
    n_susp = sum(int(r["n"]) for r in susp_rows)
    print(f"待回填停牌标记：{len(susp_rows)} 只 / {n_susp} 行")

    # 涨跌停价缺失行数
    miss = store.query_one(
        "SELECT COUNT(*) AS n FROM daily_bar WHERE data_version=? "
        "AND (limit_up IS NULL OR limit_down IS NULL)", (dv,))
    n_miss = int(miss["n"]) if miss else 0
    print(f"涨跌停价缺失：{n_miss} 行")

    if args.dry_run:
        print("dry-run，未写入")
        return 0

    if n_susp:
        store.execute(
            "UPDATE daily_bar SET suspended=1 WHERE data_version=? "
            "AND (volume IS NULL OR volume<=0) AND open=close AND suspended=0", (dv,))
        print(f"已回填停牌 {n_susp} 行")

    if n_miss:
        # 逐 symbol 回填（SQL 窗口函数计算昨收）
        # P（2026-08-16）：与 incremental._normalize_bars 同语义——ST 5% 档 +
        # 区间自校验（推导参考价必须 bracket 当日 [low,high]，复权失真/无涨跌幅
        # 限制期不回填错误值，保持 NULL 由 COALESCE 保护不覆盖）
        st_syms = {r["symbol"] for r in store.query(
            "SELECT symbol FROM instrument WHERE is_st=1")}
        syms = [r["symbol"] for r in store.query(
            "SELECT DISTINCT symbol FROM daily_bar WHERE data_version=? "
            "AND (limit_up IS NULL OR limit_down IS NULL)", (dv,))]
        done = 0
        for i in range(0, len(syms), 200):
            ch = syms[i:i + 200]
            ph = ",".join("?" * len(ch))
            rows = store.query(
                f"SELECT symbol, trade_date, close, high, low, "
                f"LAG(close) OVER (PARTITION BY symbol ORDER BY trade_date) AS prev "
                f"FROM daily_bar WHERE data_version=? AND symbol IN ({ph})", (dv, *ch))
            updates = []
            for r in rows:
                if r["prev"] is None or not r["prev"]:
                    continue
                ratio = price_limit_ratio(r["symbol"], is_st=r["symbol"] in st_syms)
                lu = round(float(r["prev"]) * (1 + ratio), 2)
                ld = round(float(r["prev"]) * (1 - ratio), 2)
                _hi = float(r["high"]) if r["high"] is not None else None
                _lo = float(r["low"]) if r["low"] is not None else None
                if (_hi is not None and _hi > lu + 0.01) or \
                        (_lo is not None and _lo < ld - 0.01):
                    continue   # 参考价可证伪——保持 NULL
                updates.append((lu, ld, r["symbol"], r["trade_date"]))
            if updates:
                store.executemany(
                    "UPDATE daily_bar SET limit_up=?, limit_down=? "
                    "WHERE symbol=? AND trade_date=? AND data_version=?", 
                    [(u[0], u[1], u[2], u[3], dv) for u in updates])
            done += len(updates)
        print(f"已回填涨跌停价 {done} 行")
    print("完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
