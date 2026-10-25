# -*- coding: utf-8 -*-
"""抓取每股现金分红 → `dividend` 表（供"股息率"因子使用）。

## 为什么补这个因子

当前模型 109 列里约 95 列是价格量能，基本面只有 roe / revenue_yoy / pe / pb / ps /
market_cap。**`dividend_yield` 是空列**——而股息率是 A 股经典的价值/股东回报因子，
与现有 pe/pb（估值）只是部分重叠：高股息还隐含"现金流真实、分红意愿稳定"。

## 数据源

baostock `query_dividend_data(code, year, yearType="report")`：
  - `dividOperateDate` —— 除权除息日（用它做 as-of，**防未来**）
  - `dividCashPsBeforeTax` —— 每股现金分红（税前）
一只股票一年可能多次分红 → 全部保留，由特征侧做滚动求和。

## 用法（服务器上并发跑）

    python scripts/fetch_dividend_yield.py --limit 20          # 试探
    python scripts/fetch_dividend_yield.py --workers 16        # 全量
"""
from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

YEARS = [str(y) for y in range(2019, 2027)]


def _to_bs_code(sym: str) -> str:
    """6 位代码 → baostock 代码（sh./sz./bj.）。"""
    s = str(sym).zfill(6)
    if s.startswith(("600", "601", "603", "605", "688", "689", "900")):
        return f"sh.{s}"
    if s.startswith(("000", "001", "002", "003", "300", "301", "200")):
        return f"sz.{s}"
    if s.startswith(("4", "8")):
        return f"bj.{s}"
    return f"sz.{s}"


# ---------------------------------------------------------------------------
# ⚠️ baostock 的登录**极重**：原实现"每只股票 login/logout"= 5,535 次登录，
# 实测被服务器限流（日志刷 "login failed!"，抓取卡死 7 分钟零进度）。
# 改为 **每个 worker 只登录一次**（Pool initializer），按块处理多只股票。
# ---------------------------------------------------------------------------
_SESSION: dict = {}


def _init_worker() -> None:
    import baostock as bs
    try:
        lg = bs.login()
        _SESSION["ok"] = (lg.error_code == "0")
    except Exception:  # noqa: BLE001
        _SESSION["ok"] = False


def _fetch_chunk(args: tuple[list[str], list[str]]) -> list[tuple]:
    """处理一批股票（同一 worker 复用同一个 baostock 会话）。"""
    syms, years = args
    if not _SESSION.get("ok"):
        return []
    import baostock as bs

    out: list[tuple] = []
    for sym in syms:
        code = _to_bs_code(sym)
        for y in years:
            try:
                rs = bs.query_dividend_data(code=code, year=y, yearType="report")
                if rs.error_code != "0":
                    continue
                idx = {f: i for i, f in enumerate(rs.fields)}
                i_ops = idx.get("dividOperateDate")
                i_cash = idx.get("dividCashPsBeforeTax")
                if i_ops is None or i_cash is None:
                    continue
                while rs.next():
                    r = rs.get_row_data()
                    d = (r[i_ops] or "").strip()
                    c = (r[i_cash] or "").strip()
                    if not d or not c:
                        continue
                    try:
                        cash = float(c)
                    except ValueError:
                        continue
                    if cash > 0:
                        out.append((str(sym).zfill(6), d, cash, "baostock"))
            except Exception:  # noqa: BLE001
                continue
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    # 见 docs/FETCH_POLICY.md：baostock 官方规则「不能并发连接访问」——
    # 原默认多并发属潜伏违规（2026-10-25 实测 8 并发 2 分钟内被封禁）。
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--years", nargs="*", default=None)
    a = ap.parse_args()

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore

    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    syms = [r["symbol"] for r in store.query(
        "SELECT DISTINCT symbol FROM daily_bar WHERE data_version='v1' ORDER BY symbol")]
    if a.limit:
        syms = syms[: a.limit]
    print(f"股票 {len(syms):,}  并发 {a.workers}  年份 {a.years or YEARS}")

    store._conn.execute(
        "CREATE TABLE IF NOT EXISTS dividend("
        " symbol TEXT NOT NULL, ex_date TEXT NOT NULL, cash_ps REAL NOT NULL,"
        " source TEXT, PRIMARY KEY(symbol, ex_date, cash_ps))")
    store._conn.commit()

    years = a.years or YEARS
    CHUNK = 40                      # 每块 40 只 → 登录次数 = workers 数
    chunks = [(syms[i:i + CHUNK], years) for i in range(0, len(syms), CHUNK)]
    rows: list[tuple] = []
    t0 = time.time()
    done = 0
    with Pool(a.workers, initializer=_init_worker) as pool:
        for part in pool.imap_unordered(_fetch_chunk, chunks, chunksize=1):
            rows.extend(part)
            done += 1
            if done % 10 == 0:
                print(f"  进度 {min(done * CHUNK, len(syms)):,}/{len(syms):,} 只  "
                      f"累计分红行 {len(rows):,}  {time.time() - t0:.0f}s", flush=True)

    print(f"抓取完成：{len(rows):,} 行  耗时 {(time.time() - t0) / 60:.1f} 分钟")
    if rows:
        store._conn.executemany(
            "INSERT OR REPLACE INTO dividend(symbol, ex_date, cash_ps, source) "
            "VALUES(?,?,?,?)", rows)
        store._conn.commit()
        n = store.query_one("SELECT COUNT(*) n FROM dividend")["n"]
        ns = store.query_one("SELECT COUNT(DISTINCT symbol) n FROM dividend")["n"]
        rng = store.query_one(
            "SELECT MIN(ex_date) a, MAX(ex_date) b FROM dividend")
        print(f"表 dividend: {n:,} 行 / {ns:,} 只  日期 {rng['a']} ~ {rng['b']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
