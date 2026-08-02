"""数据库 schema 迁移（幂等）：对任意 aiq.db 补齐新表与新列。

场景：便携版（E:\\aiq-portable\\data\\aiq.db）或其他旧库由旧版本程序
维护，缺少新版功能所需的表/列（llm_cost_daily、alert_log、事件表、
paper_position.buy_date/peak_price 等）。运行本脚本后旧库即可被
新版程序正常使用。

运行：python scripts/migrate_schema.py [--db D:/aiq-portable/data/aiq.db]
缺省 --db 时迁移 config 指定的库。
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from aiq.data.sqlite_store import SqliteStore  # noqa: E402


def migrate(db_path: str | pathlib.Path) -> list[str]:
    """打开库并补齐 schema（SqliteStore.__init__ 幂等建表+补列）。返回检查项。"""
    store = SqliteStore(db_path)
    tabs = {r["name"] for r in store.query(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    need = ["instrument", "daily_bar", "realtime_snapshot", "feature_table",
            "prediction", "news", "news_sentiment", "fundamental", "signal",
            "recommendation", "agent_verdict", "paper_account", "paper_equity",
            "paper_position", "paper_trade", "backtest_run", "backtest_trade",
            "backtest_position", "model_registry", "push_log", "cycle_log",
            "app_state", "fund_flow_daily", "limit_up_pool", "lhb_record",
            "llm_cost_daily", "alert_log", "snapshot_daily_agg",
            "forecast_event", "unlock_event", "reduce_event"]
    missing = [t for t in need if t not in tabs]
    if missing:
        # 用最新版 SqliteStore 打开即建表（__init__ 执行幂等建表）
        store = SqliteStore(db_path)
        tabs = {r["name"] for r in store.query(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        missing = [t for t in need if t not in tabs]
    cols = {r["name"] for r in store.query("PRAGMA table_info(paper_position)")}
    miss_cols = [c for c in ("buy_date", "peak_price") if c not in cols]
    if miss_cols:
        for c in miss_cols:
            store.execute(f"ALTER TABLE paper_position ADD COLUMN {c} "
                          + ("TEXT" if c == "buy_date" else "REAL"))
    # 完整性抽查
    checks = [f"{t}: {store.query_one(f'SELECT COUNT(*) AS n FROM {t}')['n']}"
              for t in ("daily_bar", "llm_cost_daily", "alert_log",
                        "forecast_event", "snapshot_daily_agg")]
    store.close()
    return [f"补建表: {missing}" if missing else "表齐全",
            f"补列: {miss_cols}" if miss_cols else "列齐全"] + checks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=None,
                        help="目标库路径（默认 config 指定）")
    args = parser.parse_args()
    if args.db:
        db = pathlib.Path(args.db)
    else:
        from aiq.config import load_config
        cfg = load_config()
        db = pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"]
    print(f"迁移目标: {db}")
    for line in migrate(db):
        print(" ", line)
    print("完成（幂等，可重复执行）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
