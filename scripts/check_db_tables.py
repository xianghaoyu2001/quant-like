"""快速检查 SQLite 数据库表清单（用于便携版面板空白排查）。

用法:
    python scripts/check_db_tables.py E:/aiq-portable/data/aiq.db
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 2:
        print("用法: python scripts/check_db_tables.py <db_path>")
        return 1
    path = Path(sys.argv[1])
    if not path.exists():
        print(f"数据库不存在: {path}")
        return 1
    conn = sqlite3.connect(str(path))
    try:
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    finally:
        conn.close()
    print(f"数据库: {path}")
    print(f"表数量: {len(tables)}")
    for t in tables:
        print("  -", t)
    required = {
        "signal", "recommendation", "paper_position", "paper_trade",
        "backtest_run", "llm_cost_daily", "app_state", "agent_verdict",
        "model_registry", "prediction",
    }
    missing = sorted(required - set(tables))
    if missing:
        print("\n缺少关键表:", ", ".join(missing))
        return 2
    print("\n关键表完整。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
