#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把指定交易日的 baostock 日线口径字段（amount/turn/pe/pb/ps）导出为 CSV。

用途（2026-10-27 夜间）：生产库 E:/aiq-portable/data/aiq.db 在 2026-10-26/27
出现 amount 全缺、10-27 的 daily_valuation 仅 12 行；而本机无法直连 baostock，
服务器 fox-c03 可以。故在服务器用**生产同款护栏**（aiq.data.baostock_client._query_df：
单锁串行 + 登录预算 + 10001011 硬停）跑一次导出，再把 CSV 拉回本地写生产库。

不做任何写库动作；只读 + 落 CSV。
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/xianghaoyu/ai-quant")

_FIELDS = "date,close,volume,amount,turn,peTTM,pbMRQ,psTTM"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", default="2026-10-26,2026-10-27")
    ap.add_argument("--out", default="/home/xianghaoyu/aiq-lab/bs_days.csv")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    from aiq.config import load_config
    from aiq.data import baostock_client as bc
    from aiq.data.rate_guard import DataProviderBanned
    from aiq.data.sqlite_store import SqliteStore

    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dates = [d.strip() for d in a.dates.split(",") if d.strip()]
    lo, hi = min(dates), max(dates)
    syms = [str(r["symbol"]).zfill(6) for r in store.query(
        "SELECT symbol FROM instrument WHERE status='active' ORDER BY symbol")]
    syms = [s for s in syms if bc.supports_symbol(s)]
    if a.limit:
        syms = syms[: a.limit]
    print(f"dates={dates} symbols={len(syms)}", flush=True)

    import baostock as bs
    n_ok = n_miss = n_err = 0
    t0 = time.time()
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["symbol", "trade_date", "close", "volume", "amount",
                    "turn", "peTTM", "pbMRQ", "psTTM"])
        for i, sym in enumerate(syms, 1):
            try:
                df = bc._query_df(
                    bs.query_history_k_data_plus,
                    code=bc._bs_code(sym), fields=_FIELDS,
                    start_date=lo, end_date=hi, frequency="d", adjustflag="3")
            except DataProviderBanned as e:
                print(f"\nBANNED at {sym}: {e}", flush=True)
                break
            except Exception as e:  # noqa: BLE001
                n_err += 1
                if n_err <= 5:
                    print(f"  ERR {sym}: {type(e).__name__}: {str(e)[:80]}", flush=True)
                continue
            if df is None or df.empty:
                n_miss += 1
                continue
            for _, row in df.iterrows():
                d = str(row["date"])[:10]
                if d not in dates:
                    continue
                w.writerow([sym, d, row.get("close"), row.get("volume"),
                            row.get("amount"), row.get("turn"),
                            row.get("peTTM"), row.get("pbMRQ"), row.get("psTTM")])
                n_ok += 1
            if i % 200 == 0:
                el = time.time() - t0
                print(f"  [{i}/{len(syms)}] rows={n_ok} miss={n_miss} err={n_err} "
                      f"{el:.0f}s ({i / max(el, 1):.2f} sym/s)", flush=True)
            if i % 2500 == 0:
                print(f"  --- 会话轮转建议：已 {i} 只，按 FETCH_POLICY 应重启进程 ---",
                      flush=True)
    print(f"DONE rows={n_ok} miss={n_miss} err={n_err} out={a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
