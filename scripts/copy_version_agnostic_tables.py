"""切换 data_version 时，把「与价格复权无关」的表复制到新版本。

## 血案（2026-10-25）

切 `data_version=v2`（统一前复权的日线重建）后，第一次训练出来的模型
`n_features` 从 106 掉到 **92**，日志里一句 `估值数据覆盖 0 只（共 5093 只）`
揭示了原因：

`daily_valuation`（666 万行）与 `fundamental`（42.7 万行）**也带 data_version 列**，
但只有 v1 行 → 所有按 v2 过滤的查询全空 → `f_pe_ttm / f_pb_mrq / f_turnover /
f_market_cap_log` 全部 NaN。其中 `f_turnover`(12.44% gain) 与
`f_market_cap_log`(12.35%) 合计占模型贡献约 **24.8%**，等于白扔四分之一。

这两张表记录的是**市场估值与财报**，与日线用哪套复权基准无关，
切版本时应当**复制**而不是留空。

## 用法

    python scripts/copy_version_agnostic_tables.py --to v2              # 从 v1 复制
    python scripts/copy_version_agnostic_tables.py --to v3 --from v2
    python scripts/copy_version_agnostic_tables.py --to v2 --dry-run
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 与复权基准无关的表（内容不随 v1/v2 变化）
VERSION_AGNOSTIC = ("daily_valuation", "fundamental")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--to", required=True, help="目标 data_version，如 v2")
    ap.add_argument("--from", dest="src", default="v1", help="源 data_version")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv[1:])

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore

    cfg = load_config()
    db = Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"]
    store = SqliteStore(db)
    print(f"DB: {db}   复制方向 {a.src} -> {a.to}")

    for table in VERSION_AGNOSTIC:
        cols = [c["name"] for c in store.query(f"PRAGMA table_info({table})")]
        if "data_version" not in cols:
            print(f"  {table}: 无 data_version 列，跳过")
            continue
        n_dst = store.query_one(
            f"SELECT COUNT(*) n FROM {table} WHERE data_version=?", (a.to,))["n"]
        if n_dst:
            print(f"  {table}: 目标版本已有 {n_dst:,} 行，跳过（幂等）")
            continue
        n_src = store.query_one(
            f"SELECT COUNT(*) n FROM {table} WHERE data_version=?", (a.src,))["n"]
        if not n_src:
            print(f"  {table}: 源版本 {a.src} 无数据，跳过")
            continue
        if a.dry_run:
            print(f"  [dry-run] {table}: 将复制 {n_src:,} 行")
            continue
        sel = ", ".join("?" if c == "data_version" else c for c in cols)
        t0 = time.time()
        store.execute(
            f"INSERT INTO {table} ({', '.join(cols)}) "
            f"SELECT {sel} FROM {table} WHERE data_version=?",
            (a.to, a.src))
        n = store.query_one(
            f"SELECT COUNT(*) n FROM {table} WHERE data_version=?", (a.to,))["n"]
        print(f"  {table}: 复制 {n:,} 行（{time.time() - t0:.1f}s）")

    print("\n完成。切换 data_version 后**必须清特征缓存**再重训——")
    print("缓存键不含估值数据内容，会复用旧(NaN)缓存（见 P0-2 同类问题）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
