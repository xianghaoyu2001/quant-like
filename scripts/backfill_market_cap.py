# -*- coding: utf-8 -*-
"""回填 `daily_valuation.market_cap`：用「股本锚定 as-of × 当日 close」补 10 月断供。

## 为什么用回填、而不是加一个 extra_factors 特征

`cap_rep` 作为"缓存后置因子"已在矩阵里验证有效（主板配对 t=+2.79、两轨 ΔIC 均
+0.0023），但它有三个落地缺点：

1. **必须在推理路径也重算** —— 否则模型含该列而实盘没有 → `lgb_predict` 缺列；
2. **每周期多花时间**（本机实测冷启动 57s、命中缓存 3.5~20s）且要维护一份锚点缓存；
3. **训练/推理两套代码路径**，容易再次出现"只在训练侧生效"的集成缺口。

回填则是**一次性修数据**：修好后现有的 `f_market_cap_log` 直接正常，
训练与推理走同一条旧路径，零性能开销、零集成风险。

## 安全措施

- 默认 `--dry-run`，只报告不写库；`--apply` 才真的 UPDATE。
- **只填 `market_cap IS NULL OR market_cap <= 0` 的行**，绝不动已有真值 → 幂等、可重跑。
- `--apply` 前自动备份 DB（`aiq.db.bak_mcapfill_<ts>`）。
- 把本次回填的参数与行数写进 `app_state['market_cap_backfill']`，可追溯。

用法：
    python scripts/backfill_market_cap.py                # 试算
    python scripts/backfill_market_cap.py --apply        # 真写
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config                       # noqa: E402
from aiq.data.sqlite_store import SqliteStore            # noqa: E402
from aiq.features.extra_factors import _load_shares_anchors  # noqa: E402
from aiq.ml.registry import current_data_version          # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="真的写库（默认只试算）")
    ap.add_argument("--chunk", type=int, default=50_000)
    a = ap.parse_args()

    cfg = load_config()
    data_dir = Path(cfg["paths"]["data_dir"])
    db = data_dir / cfg["paths"]["db_file"]
    dv = current_data_version()
    store = SqliteStore(db)

    print(f"DB={db}\ndata_version={dv}  apply={a.apply}")

    # ---- 1) 待补行 ----
    need = pd.DataFrame(store.query(
        "SELECT symbol, trade_date FROM daily_valuation "
        "WHERE (market_cap IS NULL OR market_cap <= 0) AND data_version = ?", (dv,)))
    tot = store.query_one(
        "SELECT COUNT(*) AS n FROM daily_valuation WHERE data_version = ?", (dv,))["n"]
    print(f"总行 {tot:,}  待补 {len(need):,}（{len(need) / max(tot, 1):.1%}）")
    if need.empty:
        print("无需回填。")
        return 0
    need["symbol"] = need["symbol"].astype(str).str.zfill(6)

    # ---- 2) 锚点（分段常数，带缓存）----
    anch = _load_shares_anchors(store, cfg)
    if anch is None or anch.empty:
        print("✗ 取不到股本锚点，放弃")
        return 2
    print(f"股本锚点 {len(anch):,} 行（变化点），覆盖 "
          f"{anch['symbol'].nunique():,} 只")

    # ---- 3) 当日 close ----
    dmin, dmax = need["trade_date"].min(), need["trade_date"].max()
    px = pd.DataFrame(store.query(
        "SELECT symbol, trade_date AS d, close FROM daily_bar "
        "WHERE data_version = ? AND close > 0 AND trade_date >= ? AND trade_date <= ?",
        (dv, dmin, dmax)))
    if px.empty:
        print("✗ 取不到价格，放弃")
        return 2
    px["symbol"] = px["symbol"].astype(str).str.zfill(6)
    px["close"] = pd.to_numeric(px["close"], errors="coerce")
    px["d"] = pd.to_datetime(px["d"], errors="coerce")
    px = px.dropna(subset=["d", "close"]).sort_values("d")
    print(f"价格行 {len(px):,}（{dmin} ~ {dmax}）")

    # ---- 4) as-of 股本 × close ----
    t0 = time.time()
    need["d"] = pd.to_datetime(need["trade_date"], errors="coerce")
    need = need.dropna(subset=["d"])
    m = pd.merge_asof(need.sort_values("d"), anch.sort_values("d"),
                      on="d", by="symbol", direction="backward")
    # 价格是**精确日期匹配**（不是 as-of）：merge_asof 不支持 direction="exact"，
    # 用普通 merge（按 symbol+d 内连接）语义相同。
    price_key = px.rename(columns={"close": "px"})[["symbol", "d", "px"]]
    m = m.merge(price_key, on=["symbol", "d"], how="inner")
    m["cap"] = m["shares"] * m["px"]
    m = m[np.isfinite(m["cap"]) & (m["cap"] > 0)]
    print(f"可补 {len(m):,} 行（{len(m) / max(len(need), 1):.1%}），"
          f"as-of 计算 {time.time() - t0:.1f}s")
    if m.empty:
        return 2
    q = m["cap"].quantile([0.1, 0.5, 0.9]).to_numpy()
    print(f"市值 p10/50/90 = {q[0] / 1e8:.1f}亿 / {q[1] / 1e8:.1f}亿 / {q[2] / 1e8:.0f}亿")

    # 分年统计，确认不是某一年独有的现象
    by_year = m.groupby(m["d"].dt.year).size()
    print("按年可补行数: " + ", ".join(f"{y}:{n:,}" for y, n in by_year.items()))

    if not a.apply:
        print("\n[dry-run] 未写库。加 --apply 执行。")
        return 0

    # ---- 5) 备份 + 批量写 ----
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bak = db.with_suffix(f".db.bak_mcapfill_{stamp}")
    print(f"备份 {db.name} → {bak.name} ...")
    shutil.copy2(db, bak)
    print(f"备份完成（{bak.stat().st_size / 1e9:.2f}GB）")

    rows = list(zip(m["cap"].astype(float).tolist(),
                    m["symbol"].tolist(),
                    m["trade_date"].tolist()))
    n_done = 0
    sql = ("UPDATE daily_valuation SET market_cap = ? "
           "WHERE symbol = ? AND trade_date = ? AND data_version = ? "
           "AND (market_cap IS NULL OR market_cap <= 0)")
    t1 = time.time()
    cs = store._conn.cursor() if hasattr(store, "_conn") else None
    if cs is None:
        print("✗ store 没有暴露 conn，无法批量写")
        return 2
    for i in range(0, len(rows), a.chunk):
        batch = [(c, s, d, dv) for c, s, d in rows[i:i + a.chunk]]
        cs.executemany(sql, batch)
        store._conn.commit()
        n_done += len(batch)
        print(f"  写入 {n_done:,}/{len(rows):,}", flush=True)
    print(f"写库完成 {n_done:,} 行，耗时 {time.time() - t1:.1f}s")

    # ---- 6) 复核 ----
    left = store.query_one(
        "SELECT COUNT(*) AS n FROM daily_valuation "
        "WHERE (market_cap IS NULL OR market_cap <= 0) AND data_version = ?",
        (dv,))["n"]
    print(f"复核：仍缺失 {left:,} 行（原 {len(need):,}）→ 覆盖率 "
          f"{(1 - left / max(tot, 1)):.2%}")
    try:
        store._conn.execute("INSERT OR REPLACE INTO app_state(k,v) VALUES(?,?)", ("market_cap_backfill", json.dumps({
            "ts": stamp, "rows": n_done, "method": "shares_asof_x_close",
            "backup": bak.name, "left": int(left)}, ensure_ascii=False))); store._conn.commit()
        print("已记录到 app_state['market_cap_backfill']")
    except Exception as e:  # noqa: BLE001
        print(f"记录 app_state 失败（不影响数据）: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
