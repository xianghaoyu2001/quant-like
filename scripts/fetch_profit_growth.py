# -*- coding: utf-8 -*-
"""抓取季度成长指标 → `growth` 表（供"净利润同比"因子使用）。

## 为什么补这个因子

`fundamental.net_profit_yoy` 全空（0/427,115），而特征管道早已把它接进模型
（`fundamental.py::_FUND_COLS`，且 `pipeline.py` 把它列进 `_INDUSTRY_NEUTRAL_COLS`
做行业中性化）。现有基本面只有 roe / revenue_yoy / pe / pb / ps / market_cap——
**营收同比 ≠ 利润同比**（毛利率变化会让两者背离），后者才是盈利质量核心。

## 数据源选择

用 baostock `query_growth_data(code, year, quarter)`：**直接给 `YOYNI`
（净利润同比增长率）**，比 `query_profit_data` + 自己算 4 季同比更省一次基线抓取，
并且同一行还带 `YOYEquity / YOYAsset / YOYEPSBasic / YOYPNI`（未来可扩展）。

## ⚠️ 登录成本（2026-10-24 实测事故）

baostock 的 `login` 是重操作且**会限流封 IP**。第一版 `fetch_dividend_yield.py`
按"每股票 login 一次"跑 → 5,535 次登录 → 服务器 IP 被列入黑名单
（`10001011 黑名单用户`）。因此本脚本：
- **每个 worker 只登录一次**（`Pool(initializer=...)`）；
- 按块处理（40 只/块）；
- 默认并发 6，不要调太高。

## 用法

    python scripts/fetch_profit_growth.py --workers 6
"""
from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

YEARS = list(range(2022, 2027))      # 5 年：覆盖训练窗 + 衰减半衰期
QUARTERS = (1, 2, 3, 4)
_SESSION: dict = {}


def _to_bs_code(sym: str) -> str:
    s = str(sym).zfill(6)
    if s.startswith(("600", "601", "603", "605", "688", "689", "900")):
        return f"sh.{s}"
    if s.startswith(("000", "001", "002", "003", "300", "301", "200")):
        return f"sz.{s}"
    if s.startswith(("4", "8")):
        return f"bj.{s}"
    return f"sz.{s}"


def _login() -> bool:
    """登录并记录状态。baostock 会话会超时失效 → 必须在失败时能重登。"""
    import baostock as bs
    try:
        lg = bs.login()
        _SESSION["ok"] = (lg.error_code == "0")
    except Exception:  # noqa: BLE001
        _SESSION["ok"] = False
    return bool(_SESSION["ok"])


def _init_worker() -> None:
    _login()


def _fetch_chunk(args: tuple[list[str], list[int]]) -> list[tuple]:
    syms, years = args
    if not _SESSION.get("ok"):
        return []
    import baostock as bs

    out: list[tuple] = []
    for sym in syms:
        code = _to_bs_code(sym)
        for y in years:
            for q in QUARTERS:
                try:
                    rs = bs.query_growth_data(code=code, year=y, quarter=q)
                    if rs.error_code != "0":
                        # 会话超时/掉线是常态（实测跑十几分钟后全部 worker 静默
                        # 返回 0 行）→ 重登一次再试，仍失败才跳过。
                        if _login():
                            rs = bs.query_growth_data(code=code, year=y, quarter=q)
                        if rs.error_code != "0":
                            continue
                    idx = {f: i for i, f in enumerate(rs.fields)}
                    i_st, i_pub = idx.get("statDate"), idx.get("pubDate")
                    i_ni = idx.get("YOYNI")
                    if i_st is None or i_ni is None:
                        continue
                    while rs.next():
                        r = rs.get_row_data()
                        st = (r[i_st] or "").strip()
                        v = (r[i_ni] or "").strip()
                        pub = (r[i_pub] or "").strip() if i_pub is not None else ""
                        if not st or not v:
                            continue
                        try:
                            f = float(v)
                        except ValueError:
                            continue
                        out.append((str(sym).zfill(6), st, pub or st, f, "baostock"))
                except Exception:  # noqa: BLE001
                    continue
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    # 见 docs/FETCH_POLICY.md：baostock 官方规则「不能并发连接访问」——
    # 原默认多并发属潜伏违规（2026-10-25 实测 8 并发 2 分钟内被封禁）。
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore

    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    syms = [r["symbol"] for r in store.query(
        "SELECT DISTINCT symbol FROM daily_bar WHERE data_version='v1' ORDER BY symbol")]

    store._conn.execute(
        "CREATE TABLE IF NOT EXISTS growth("
        " symbol TEXT NOT NULL, stat_date TEXT NOT NULL, pub_date TEXT,"
        " net_profit_yoy REAL NOT NULL, source TEXT, PRIMARY KEY(symbol, stat_date))")
    store._conn.commit()

    # 断点续传：已抓过的股票直接跳过（本脚本按块增量写库，中断不丢进度）
    done_syms = {r["symbol"] for r in store.query(
        "SELECT DISTINCT symbol FROM growth")}
    if done_syms:
        before = len(syms)
        syms = [s_ for s_ in syms if s_ not in done_syms]
        print(f"断点续传：已完成 {len(done_syms):,} 只 → 剩余 {len(syms):,}"
              f"（原 {before:,}）", flush=True)
    if a.limit:
        syms = syms[: a.limit]
    print(f"股票 {len(syms):,}  并发 {a.workers}  年份 {YEARS}", flush=True)
    if not syms:
        print("全部已完成。")
        return 0

    CHUNK = 40
    chunks = [(syms[i:i + CHUNK], YEARS) for i in range(0, len(syms), CHUNK)]
    rows: list[tuple] = []
    t0 = time.time()
    done = 0
    with Pool(a.workers, initializer=_init_worker) as pool:
        for part in pool.imap_unordered(_fetch_chunk, chunks, chunksize=1):
            rows.extend(part)
            done += 1
            # **增量写库**：每块立刻落盘，中断不丢进度（配合断点续传）
            if part:
                store._conn.executemany(
                    "INSERT OR REPLACE INTO growth(symbol, stat_date, pub_date, "
                    "net_profit_yoy, source) VALUES(?,?,?,?,?)", part)
                store._conn.commit()
            if done % 5 == 0:
                n = store.query_one("SELECT COUNT(*) n FROM growth")["n"]
                print(f"  进度 {min(done * CHUNK, len(syms)):,}/{len(syms):,} 只  "
                      f"本次 {len(rows):,} 行  表内 {n:,} 行  "
                      f"{time.time() - t0:.0f}s", flush=True)

    print(f"抓取完成：{len(rows):,} 行  耗时 {(time.time() - t0) / 60:.1f} 分钟")
    if rows:
        store._conn.executemany(
            "INSERT OR REPLACE INTO growth(symbol, stat_date, pub_date, "
            "net_profit_yoy, source) VALUES(?,?,?,?,?)", rows)
        store._conn.commit()
        n = store.query_one("SELECT COUNT(*) n FROM growth")["n"]
        ns = store.query_one("SELECT COUNT(DISTINCT symbol) n FROM growth")["n"]
        rng = store.query_one("SELECT MIN(stat_date) a, MAX(stat_date) b FROM growth")
        print(f"表 growth: {n:,} 行 / {ns:,} 只  报告期 {rng['a']} ~ {rng['b']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
