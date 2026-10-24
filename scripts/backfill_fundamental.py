# -*- coding: utf-8 -*-
"""把股息率与净利润同比回填进 `fundamental`（现有特征直接生效，零代码改动）。

## 为什么回填而不是加额外因子

`aiq/features/fundamental.py` 的 `_FUND_COLS` **早已包含** `dividend_yield` 与
`net_profit_yoy`，`pipeline.py` 还把后者列进 `_INDUSTRY_NEUTRAL_COLS` 做行业中性化。
但 `fundamental` 表里这两列**全空**（0/427,115）——特征一直存在，只是没数据。

回填后：训练与推理走同一条旧路径，**零性能开销、零集成风险**
（与 2026-10-24 的 market_cap 回填同一套思路）。

## 两个因子的口径

### 股息率 `dividend_yield`

    股息率(t) = 近 12 个月每股现金分红(≤ announce_date) / announce_date 当日收盘价

- 分红来自 `dividend` 表（baostock，`ex_date` 除权日）；
- 价格用 **announce_date 当日或之前最近一个交易日**收盘（merge_asof，防未来）；
- 只在 `announce_date` 时点用当时已知的分红——不用未来分红。

### 净利润同比 `net_profit_yoy`

    同比 = netProfit(statDate) / netProfit(statDate − 1 年) − 1

- 来自 `profit` 表（baostock，含 `pub_date`）；
- 按 (symbol, report_date) 更新既有 `fundamental` 行——**不新增行**，避免主键冲突
  和"凭空多出一期财报"污染 as-of 语义。

## 安全措施

默认 `--dry-run`；`--apply` 前自动备份 DB；只更新 `IS NULL` 的单元格（幂等）。

用法：
    python scripts/backfill_fundamental.py            # 试算
    python scripts/backfill_fundamental.py --apply    # 真写
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config             # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402
from aiq.ml.registry import current_data_version  # noqa: E402

START = "2019-01-01"


def _ttm_dividend(div: pd.DataFrame, targets: pd.DataFrame) -> pd.Series:
    """对每个 (symbol, d) 求 (d−365, d] 窗口内的现金分红合计。"""
    out = np.full(len(targets), np.nan)
    if div.empty:
        return pd.Series(out, index=targets.index)
    div = div.copy()
    div["ex_date"] = pd.to_datetime(div["ex_date"], errors="coerce")
    div = div.dropna(subset=["ex_date"]).sort_values("ex_date")
    tgt = targets.copy()
    tgt["d"] = pd.to_datetime(tgt["d"], errors="coerce")
    for sym, g in tgt.groupby("symbol", sort=False):
        dd = div[div["symbol"] == sym]
        if dd.empty:
            continue
        ex = dd["ex_date"].to_numpy()
        cash = dd["cash_ps"].to_numpy(dtype=float)
        cum = np.cumsum(cash)
        q = pd.to_datetime(g["d"]).to_numpy()
        hi = np.searchsorted(ex, q, side="right")             # ≤ d 的个数
        lo = np.searchsorted(ex, q - np.timedelta64(365, "D"), side="right")
        s = np.where(hi > 0, cum[np.clip(hi - 1, 0, len(cum) - 1)], 0.0)
        p = np.where(lo > 0, cum[np.clip(lo - 1, 0, len(cum) - 1)], 0.0)
        out[g.index.to_numpy()] = s - p
    return pd.Series(out, index=targets.index)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    cfg = load_config()
    data_dir = Path(cfg["paths"]["data_dir"])
    db = data_dir / cfg["paths"]["db_file"]
    dv = current_data_version()
    store = SqliteStore(db)
    print(f"DB={db}\ndata_version={dv}  apply={a.apply}")

    # ---------- 1) 股息率 ----------
    fund = pd.DataFrame(store.query(
        "SELECT symbol, announce_date, report_date FROM fundamental "
        "WHERE announce_date >= ? AND data_version = ?", (START, dv)))
    print(f"\n[股息率] fundamental 候选行 {len(fund):,}")
    dy_rows = []
    if not fund.empty and store.query_one(
            "SELECT COUNT(*) n FROM sqlite_master WHERE type='table' AND name='dividend'"
    )["n"]:
        div = pd.DataFrame(store.query(
            "SELECT symbol, ex_date, cash_ps FROM dividend"))
        print(f"  dividend 表 {len(div):,} 行 / {div['symbol'].nunique():,} 只")
        # 价格：announce_date 当日或之前最近交易日
        dmin = fund["announce_date"].min()
        dmax = fund["announce_date"].max()
        px = pd.DataFrame(store.query(
            "SELECT symbol, trade_date AS d, close FROM daily_bar "
            "WHERE data_version = ? AND close > 0 AND trade_date >= ? AND trade_date <= ?",
            (dv, dmin, dmax)))
        px["d"] = pd.to_datetime(px["d"], errors="coerce")
        px["close"] = pd.to_numeric(px["close"], errors="coerce")
        px = px.dropna().sort_values("d")
        tgt = fund.copy()
        tgt["symbol"] = tgt["symbol"].astype(str).str.zfill(6)
        tgt["d"] = pd.to_datetime(tgt["announce_date"], errors="coerce")
        tgt = tgt.dropna(subset=["d"]).sort_values("d").reset_index(drop=True)
        m = pd.merge_asof(tgt, px, on="d", by="symbol", direction="backward")
        t0 = time.time()
        m["ttm_div"] = _ttm_dividend(div, m[["symbol", "d"]])
        # ⚠️ 口径：`dividend` 表只覆盖有分红记录的股票（实测 4,716/5,535）。
        # 对**表里根本没有该股票**行情的，无法区分"确实不分红"与"数据缺失"
        # → 必须置 NaN，不能当成 0（否则把 819 只股票的"未知"错标成"零股息"，
        # 这是一个会被模型学到的假信号）。
        _has_div = set(div["symbol"].astype(str).str.zfill(6).unique())
        m["dy"] = m["ttm_div"] / m["close"]
        m.loc[~m["symbol"].isin(_has_div), "dy"] = np.nan
        m["dy"] = m["dy"].where(np.isfinite(m["dy"]) & (m["dy"] >= 0) & (m["dy"] < 1))
        ok = int(m["dy"].notna().sum())
        print(f"  可算 {ok:,}/{len(m):,} 行（{ok / max(len(m), 1):.1%}）  "
              f"{time.time() - t0:.1f}s")
        if ok:
            q = m["dy"].dropna().quantile([0.1, 0.5, 0.9]).to_numpy()
            print(f"  股息率 p10/50/90 = {q[0]:.4f} / {q[1]:.4f} / {q[2]:.4f}")
            dy_rows = list(zip(m.loc[m["dy"].notna(), "dy"].astype(float),
                               m.loc[m["dy"].notna(), "symbol"],
                               m.loc[m["dy"].notna(), "announce_date"]))
    else:
        print("  ✗ 无 dividend 表（先跑 fetch_dividend_yield.py）")

    # ---------- 2) 净利润同比 ----------
    npy_rows = []
    # 首选 `growth` 表（东财批量业绩报表，直接带 `净利润-同比增长`）
    if store.query_one(
            "SELECT COUNT(*) n FROM sqlite_master WHERE type='table' AND name='growth'"
    )["n"]:
        g = pd.DataFrame(store.query(
            "SELECT symbol, stat_date, net_profit_yoy FROM growth "
            "WHERE net_profit_yoy IS NOT NULL"))
        print(f"\n[净利润同比] growth 表 {len(g):,} 行 / "
              f"{g['symbol'].nunique() if not g.empty else 0:,} 只（东财 yjbb）")
        if not g.empty:
            g["net_profit_yoy"] = pd.to_numeric(g["net_profit_yoy"], errors="coerce")
            # 单位：东财给的是**百分数**（如 32.59 = +32.59%），与 revenue_yoy 一致
            g = g[np.isfinite(g["net_profit_yoy"]) & (g["net_profit_yoy"].abs() < 5000)]
            npy_rows = list(zip(g["net_profit_yoy"].astype(float), g["symbol"],
                                g["stat_date"].astype(str)))
            q = g["net_profit_yoy"].quantile([0.1, 0.5, 0.9]).to_numpy()
            print(f"  可比 {len(npy_rows):,} 行  "
                  f"同比 p10/50/90 = {q[0]:+.2f}% / {q[1]:+.2f}% / {q[2]:+.2f}%")
    elif store.query_one(
            "SELECT COUNT(*) n FROM sqlite_master WHERE type='table' AND name='profit'"
    )["n"]:
        pf = pd.DataFrame(store.query(
            "SELECT symbol, stat_date, net_profit FROM profit"))
        print(f"\n[净利润同比] profit 表 {len(pf):,} 行 / {pf['symbol'].nunique():,} 只")
        pf["stat_date"] = pd.to_datetime(pf["stat_date"], errors="coerce")
        pf = pf.dropna(subset=["stat_date"])
        pf["prev"] = pf["stat_date"] - pd.DateOffset(years=1)
        prev = pf[["symbol", "stat_date", "net_profit"]].rename(
            columns={"stat_date": "prev", "net_profit": "prev_np"})
        j = pf.merge(prev, on=["symbol", "prev"], how="left")
        j["yoy"] = j["net_profit"] / j["prev_np"] - 1.0
        j["yoy"] = j["yoy"].where(np.isfinite(j["yoy"]) & (j["yoy"].abs() < 50))
        ok = int(j["yoy"].notna().sum())
        print(f"  可算 {ok:,}/{len(j):,} 行（{ok / max(len(j), 1):.1%}）")
        if ok:
            q = j["yoy"].dropna().quantile([0.1, 0.5, 0.9]).to_numpy()
            print(f"  同比 p10/50/90 = {q[0]:+.3f} / {q[1]:+.3f} / {q[2]:+.3f}")
            jj = j.loc[j["yoy"].notna()]
            npy_rows = list(zip(jj["yoy"].astype(float), jj["symbol"],
                                jj["stat_date"].dt.strftime("%Y-%m-%d")))
    else:
        print("\n[净利润同比] ✗ 无 profit 表（先跑 fetch_profit_growth.py）")

    if not a.apply:
        print("\n[dry-run] 未写库。加 --apply 执行。")
        return 0
    if not dy_rows and not npy_rows:
        print("\n没有可写的数据。")
        return 1

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bak = db.with_suffix(f".db.bak_fundfill_{stamp}")
    print(f"\n备份 {db.name} → {bak.name} ...")
    shutil.copy2(db, bak)
    print(f"备份完成（{bak.stat().st_size / 1e9:.2f}GB）")

    cs = store._conn.cursor()
    if dy_rows:
        cs.executemany(
            "UPDATE fundamental SET dividend_yield = ? "
            "WHERE symbol = ? AND announce_date = ? AND data_version = ? "
            "AND dividend_yield IS NULL", [(v, s, d, dv) for v, s, d in dy_rows])
        store._conn.commit()
        print(f"写入 dividend_yield: {len(dy_rows):,} 行")
    if npy_rows:
        cs.executemany(
            "UPDATE fundamental SET net_profit_yoy = ? "
            "WHERE symbol = ? AND report_date = ? AND data_version = ? "
            "AND net_profit_yoy IS NULL", [(v, s, d, dv) for v, s, d in npy_rows])
        store._conn.commit()
        print(f"写入 net_profit_yoy: {len(npy_rows):,} 行")

    # 溯源记录（与 backfill_market_cap 同一约定）：可追溯"这列是哪次回填的"
    try:
        import json as _json
        _rec = {"ts": stamp, "backup": bak.name,
                "dividend_yield_rows": len(dy_rows),
                "net_profit_yoy_rows": len(npy_rows),
                "method_div": "ttm_dividend(announce_date)/close",
                "method_npy": "em_yjbb 净利润同比(按 report_date 更新)"}
        store._conn.execute(
            "INSERT OR REPLACE INTO app_state(k, v) VALUES(?, ?)",
            ("fundamental_backfill", _json.dumps(_rec, ensure_ascii=False)))
        store._conn.commit()
        print("已记录到 app_state['fundamental_backfill']")
    except Exception as e:  # noqa: BLE001
        print(f"记录 app_state 失败（不影响数据）: {e}")

    for col in ("dividend_yield", "net_profit_yoy"):
        n = store.query_one(
            f"SELECT COUNT(*) n FROM fundamental WHERE {col} IS NOT NULL")["n"]
        print(f"复核 {col}: 非空 {n:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
