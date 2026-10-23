# -*- coding: utf-8 -*-
"""在**指定的交易日**跑一次 dry-run 周期（CLI 的 --force 不能越过"非交易日"检查）。

用途：周末验证特征/模型改动。把 now 钉在最近一个有数据的交易日，
走的是与生产完全相同的 pipeline（只跳过下单/推送）。
"""
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config            # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402
from aiq.pipeline.cycle import run_cycle       # noqa: E402

cfg = load_config()
s = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
mx = s.query_one("SELECT MAX(trade_date) AS m FROM daily_bar")["m"]
now = pd.Timestamp(f"{mx} 15:00")
print(f"钉定时间 now={now}（数据末日 {mx}）", flush=True)

t0 = time.time()
res = run_cycle(now=now, dry_run=True, force=True)
print(f"\n周期耗时 {time.time() - t0:.0f}s", flush=True)
print(f"结果: {res}", flush=True)
