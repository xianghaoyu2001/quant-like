"""历史情绪快照回填（P1-10）：逐日回填涨停池 + 龙虎榜到库。

资金流历史接口被东财封锁，无法回填（靠每日收盘增量累计）。
运行：python scripts/backfill_sentiment.py [--start 2024-01-01] [--limit 0]
依赖：网络可用（akshare 东财）；失败单日跳过不中断。
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from aiq.config import load_config  # noqa: E402
from aiq.data.incremental import update_sentiment_data  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def backfill(store: SqliteStore, start: str, limit: int = 0) -> int:
    """按库内交易日逐日回填情绪数据，返回成功天数。"""
    rows = store.query(
        "SELECT DISTINCT trade_date FROM daily_bar WHERE trade_date>=? "
        "ORDER BY trade_date", (start,))
    dates = [r["trade_date"] for r in rows]
    if limit:
        dates = dates[:limit]
    ok = 0
    for i, d in enumerate(dates):
        try:
            update_sentiment_data(store, date=d)
            ok += 1
        except Exception as e:  # noqa: BLE001
            logger.warning("回填 %s 失败: %s", d, e)
        if (i + 1) % 20 == 0:
            logger.info("回填进度 %d/%d", i + 1, len(dates))
    logger.info("回填完成: %d/%d 天", ok, len(dates))
    return ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--limit", type=int, default=0, help="只回填前 N 天（调试用）")
    args = parser.parse_args()
    cfg = load_config()
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    return 0 if backfill(store, args.start, args.limit) else 1


if __name__ == "__main__":
    raise SystemExit(main())
