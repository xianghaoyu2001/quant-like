"""在指定日期/时间跑一次完整周期——**部署验证**用，不受交易日/交易时段限制。

## 为什么需要它

生产周期的入口有若干"防误触发"闸门：
  - `CycleContext` 会因非交易日直接跳过；
  - `paper` 阶段只在 09:15–15:05 成交；
  - CLI 的 `--force` **不能**绕过非交易日检查（它只跳过重入锁）。

所以周六想验证"新模型 + 新数据 + 新 schema 能不能跑通"，必须显式钉住 `now`。

## 用法

    # 安全验证（dry-run：跑数据/特征/打分/推荐/报告，不写成交、不推送）
    python scripts/run_cycle_on_date.py

    # 指定日期与时刻（时刻决定模拟盘是否成交：须在 09:15–15:05 内）
    python scripts/run_cycle_on_date.py --date 2026-10-23 --time 15:05

## ⚠️ 两个实测踩坑（2026-10-24）

1. **验证要用收盘后的时刻（如 15:05），不要用盘中时刻**。
   特征阶段依赖"当日完整日线"；盘中时刻（如 10:00）在**非交易日**没有实时快照可
   合并，而当日日线又不算完成 → `特征计算为空`。（交易日盘中跑是正常的，
   因为快照阶段能拿到实时行情。）

2. **被 kill 的周期会留下陈旧的 `data/cycle.lock`**，后续周期会
   `skip_overlap`。锁文件里带 pid，判断该 pid 已不存在即可安全删除。

    # 真实执行（会写模拟盘成交与权益；慎用）
    python scripts/run_cycle_on_date.py --live
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config                      # noqa: E402
from aiq.data.sqlite_store import SqliteStore            # noqa: E402
from aiq.pipeline.cycle import run_cycle                 # noqa: E402

TZ = ZoneInfo("Asia/Shanghai")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None,
                    help="决策日 YYYY-MM-DD（缺省=库内最后一个交易日）")
    ap.add_argument("--time", default="10:00",
                    help="钉住的时刻 HH:MM（09:15–15:05 内才会触发模拟盘成交）")
    ap.add_argument("--live", action="store_true",
                    help="真实执行（写模拟盘成交/权益并推送）；缺省 dry-run")
    a = ap.parse_args()

    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    if a.date:
        day = a.date
    else:
        row = store.query_one("SELECT MAX(trade_date) AS m FROM daily_bar")
        day = str(row["m"])[:10]
    hh, mm = (a.time.split(":") + ["00"])[:2]
    now = datetime.fromisoformat(f"{day}T{int(hh):02d}:{int(mm):02d}:00").replace(tzinfo=TZ)

    print(f"决策时点 = {now.isoformat()}  dry_run={not a.live}", flush=True)
    ok = run_cycle(now=now, dry_run=not a.live, force=True)
    print(f"周期结果 ok={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
