# -*- coding: utf-8 -*-
"""把本机回填的 `fundamental.dividend_yield` / `net_profit_yoy` 同步到服务器。

## 为什么需要

评估新因子要在服务器上重训（本地 16GB 跑一次 5.5 小时，服务器 22+47 分钟），
但**服务器的库是副本**，不含本机的回填结果。两库除回填外一致，所以只需搬
"(键, 值)" 对，用 UPDATE 打补丁——不需要搬整个 3GB 库。

## 用法

    # 本机：导出
    python scripts/sync_fundamental_backfill.py --export E:\\aiq-portable\\_fundsync.csv

    # 服务器：导入（先 scp 上去）
    AIQ_CONFIG=~/config_server.yaml python3 scripts/sync_fundamental_backfill.py \
        --import ~/_fundsync.csv

只更新 `IS NULL` 的单元格 → **幂等**，可重复跑。
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config             # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402
from aiq.ml.registry import current_data_version  # noqa: E402

COLS = (("dividend_yield", "announce_date"),
        ("net_profit_yoy", "report_date"))


def _store() -> SqliteStore:
    cfg = load_config()
    return SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])


def do_export(path: Path) -> int:
    s = _store()
    dv = current_data_version()
    rows = 0
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["col", "symbol", "key_date", "value"])
        for col, key in COLS:
            got = s.query(
                f"SELECT symbol, {key} AS k, {col} AS v FROM fundamental "
                f"WHERE {col} IS NOT NULL AND data_version = ?", (dv,))
            for r in got:
                w.writerow([col, r["symbol"], r["k"], repr(float(r["v"]))])
            print(f"  导出 {col}: {len(got):,} 行")
            rows += len(got)
    print(f"已写 {path}（{rows:,} 行）")
    return 0


def do_import(path: Path) -> int:
    s = _store()
    dv = current_data_version()
    # 按列分组，批量 UPDATE
    buckets: dict[str, list[tuple]] = {c: [] for c, _ in COLS}
    with open(path, newline="", encoding="utf-8") as f:
        for rec in csv.DictReader(f):
            col = rec["col"]
            if col in buckets:
                buckets[col].append(
                    (float(rec["value"]), rec["symbol"], rec["key_date"]))
    total = 0
    for col, key in COLS:
        rows = buckets[col]
        if not rows:
            continue
        sql = (f"UPDATE fundamental SET {col} = ? "
               f"WHERE symbol = ? AND {key} = ? AND data_version = ? "
               f"AND {col} IS NULL")
        s._conn.executemany(sql, [(v, sym, d, dv) for v, sym, d in rows])
        s._conn.commit()
        total += len(rows)
        n = s.query_one(
            f"SELECT COUNT(*) n FROM fundamental WHERE {col} IS NOT NULL")["n"]
        print(f"  {col}: 尝试 {len(rows):,} 行 → 表内非空 {n:,}")
    print(f"导入完成（{total:,} 行）")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default=None)
    ap.add_argument("--import", dest="import_path", default=None)
    a = ap.parse_args()
    if a.export:
        return do_export(Path(a.export))
    if a.import_path:
        return do_import(Path(a.import_path))
    print("需要 --export 或 --import")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
