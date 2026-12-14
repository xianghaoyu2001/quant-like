# -*- coding: utf-8 -*-
"""分阶段计时 fetch_valuation.main 的每一步，定位 hang。"""
from __future__ import annotations

import pathlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

t0 = time.perf_counter()


def mark(msg: str) -> None:
    print(f"[{time.perf_counter() - t0:7.2f}s] {msg}", flush=True)


mark("start")
from aiq.config import load_config  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402
from aiq.ml import registry  # noqa: E402
mark("imports ok")
cfg = load_config()
mark(f"config: {cfg['paths']['data_dir']}")
store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
mark("store opened")
dv = registry.current_data_version()
mark(f"dv={dv}")
end = store.query_one("SELECT MAX(trade_date) AS mx FROM daily_bar")["mx"]
mark(f"end={end}")
print("  (跳过缺口探测 SQL，改用固定窗口)", flush=True)
start = "2026-09-28"
rows = store.query("SELECT DISTINCT trade_date FROM daily_bar WHERE trade_date>=? "
                   "AND trade_date<=? ORDER BY trade_date", (start, end))
dates = [r["trade_date"] for r in rows]
mark(f"trading dates={len(dates)} {dates[:3]}...{dates[-1:]}")
syms = [r["symbol"] for r in store.query(
    "SELECT symbol FROM instrument WHERE status='active' ORDER BY symbol")]
mark(f"symbols={len(syms)}")
from aiq.data.baostock_client import fetch_valuation as bs_val, supports_symbol  # noqa: E402
mark("baostock module imported")
test = [s for s in syms if supports_symbol(s)][:2]
mark(f"test syms={test}")
for s in test:
    v = bs_val(s, dates[0], dates[-1])
    mark(f"  {s}: rows={len(v)} cols={list(v.columns)}")
mark("done")
