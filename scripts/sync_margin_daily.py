# -*- coding: utf-8 -*-
"""同步 `margin_daily` 两融明细表（本地抓取 → 服务器训练）。

服务器没装 akshare（且两融接口在本地已验证可用），所以数据只能本地抓、
再导过去。本脚本走 CSV 中间层，幂等（INSERT OR REPLACE）。

    python scripts/sync_margin_daily.py --export E:\\aiq-portable\\_margin.csv
    # scp 到服务器后
    python scripts/sync_margin_daily.py --import ~/_margin.csv

导出量级：1,250 天 × ~3,000 只 ≈ 380 万行 ≈ 250 MB（gzip 后约 60 MB）。
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_COLS = ("trade_date", "symbol", "exchange", "margin_bal",
         "margin_buy", "margin_repay", "short_bal", "total_bal")

_DDL = (
    "CREATE TABLE IF NOT EXISTS margin_daily("
    " trade_date TEXT NOT NULL, symbol TEXT NOT NULL, exchange TEXT,"
    " margin_bal REAL, margin_buy REAL, margin_repay REAL,"
    " short_bal REAL, total_bal REAL, PRIMARY KEY(trade_date, symbol))")


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--export", help="导出到指定 CSV 路径")
    g.add_argument("--import", dest="imp", help="从指定 CSV 导入")
    a = ap.parse_args()

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore

    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    store._conn.execute(_DDL)
    store._conn.commit()

    if a.export:
        p = Path(a.export)
        rows = store.query(
            f"SELECT {', '.join(_COLS)} FROM margin_daily ORDER BY trade_date, symbol")
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(_COLS)
            for r in rows:
                w.writerow([r[c] for c in _COLS])
        print(f"导出 margin_daily {len(rows):,} 行 → {p} "
              f"({p.stat().st_size / 1e6:.1f} MB)")
        return 0

    p = Path(a.imp).expanduser()
    if not p.exists():
        print(f"文件不存在: {p}")
        return 2
    batch: list[tuple] = []
    total = 0
    with p.open(encoding="utf-8") as f:
        rd = csv.reader(f)
        head = next(rd)
        assert list(head) == list(_COLS), f"表头不匹配: {head}"
        for row in rd:
            try:
                batch.append((
                    row[0], row[1], row[2] or None,
                    float(row[3]) if row[3] else None,
                    float(row[4]) if row[4] else None,
                    float(row[5]) if row[5] else None,
                    float(row[6]) if row[6] else None,
                    float(row[7]) if row[7] else None))
            except (ValueError, IndexError):
                continue
            if len(batch) >= 20000:
                store._conn.executemany(
                    "INSERT OR REPLACE INTO margin_daily("
                    f"{', '.join(_COLS)}) VALUES(?,?,?,?,?,?,?,?)", batch)
                store._conn.commit()
                total += len(batch)
                batch = []
    if batch:
        store._conn.executemany(
            "INSERT OR REPLACE INTO margin_daily("
            f"{', '.join(_COLS)}) VALUES(?,?,?,?,?,?,?,?)", batch)
        store._conn.commit()
        total += len(batch)
    n = store.query("SELECT COUNT(*) n FROM margin_daily")[0]["n"]
    nd = store.query("SELECT COUNT(DISTINCT trade_date) d FROM margin_daily")[0]["d"]
    rng = store.query(
        "SELECT MIN(trade_date) a, MAX(trade_date) b FROM margin_daily")[0]
    print(f"导入 {total:,} 行；表内 {n:,} 行 / {nd} 天 ({rng['a']} ~ {rng['b']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
