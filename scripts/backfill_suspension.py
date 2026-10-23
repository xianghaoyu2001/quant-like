"""回填停牌标记与涨跌停参考价（维护脚本；A 审计 P1-1 / P1-2 / P0-1 修复）。

背景
----
增量写路径（`aiq.data.incremental._normalize_bars`）只处理**当日抓取窗口**内的
行，且只在字段缺失时推导；因此历史库里：
  - `suspended` 基本恒 0（生产库实测 40 / 7,744,573 行），"无量同价"的真停牌
    行约 7,636 行从未被标记；
  - `limit_up` / `limit_down` 在 2026-08 断源期有 4.2 万行 NULL。

推导规则（**与 `_normalize_bars` 同一口径，勿各写一套**）
--------------------------------------------------------
1. 停牌 `suspended=1`：`(volume IS NULL OR volume<=0) AND open=close`
   （无量 + 开收同价）。`open`/`close` 任一为 NULL 时不成立（不可证伪即不标）。
   注意：本脚本只 **置 1**，从不置 0 —— 已标记的停牌行不会被历史回填抹掉。
2. 涨跌停参考价：`昨收 × (1 ± price_limit_ratio(symbol, is_st))`，四舍五入 2 位。
   - 昨收 = 同 symbol 上一条 `close`（SQL `LAG` 窗口，**与库内同一价格空间**）；
   - `price_limit_ratio` 覆盖 科创板/创业板 20%、北交所 30%、主板 ST 5%
     （2026-10-23 修复：原实现缺北交所档，920/83x/87x 全落 10% 兜底）；
   - **区间自校验**：推导出的参考价必须 bracket 当日 `[low, high]`，否则视为
     不可信（前复权失真 / 新股无涨跌幅限制期 / 跨复权基切换），保持 NULL ——
     绝不下发可被当日行情证伪的参考价。
   - `COALESCE` 写入：已存在的参考价永不被覆盖（只补 NULL）。
3. 与 `_normalize_bars` 的唯一已知差异：pandas 侧先用 `_drop_polluted` 剔除
   |收益|>1000% 的污染行再做 prev 参照；本脚本直接用 `LAG(close)`。污染行做 prev
   时推导出的参考价必然被 bracket 校验否掉 → 结果仍是 NULL（安全方向），
   只是"能补的行"可能略少。

安全措施
--------
- 扫描阶段用 `mode=ro` 只读连接，不触碰库；写入阶段用独立连接 +
  `BEGIN IMMEDIATE` + `busy_timeout`，**分块提交**（每块 1~2 秒），避免与
  实盘周期（每 60 分钟一次）抢锁。
- 写前把受影响行**原值**备份到 `daily_bar_bak_<ts>_susp` /
  `daily_bar_bak_<ts>_limit`（含 rowid），回滚一条 SQL 即可。
- `--dry-run` 只报数不写；`--only susp|limit` 可只跑一半。

用法::

    python scripts/backfill_suspension.py --dry-run
    python scripts/backfill_suspension.py --only susp
    python scripts/backfill_suspension.py                    # susp + limit 全量
    python scripts/backfill_suspension.py --only limit --limit-symbols 50
"""

from __future__ import annotations

import argparse
import pathlib
import sqlite3
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from aiq.common.constants import price_limit_ratio  # noqa: E402
from aiq.common.timezone import now as tz_now  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402,F401  (仅为保持 import 兼容/测试可注入)
from aiq.ml import registry  # noqa: E402


def _stamp() -> str:
    """备份表后缀：统一用 Asia/Shanghai（进程 localtime 可能是 UTC，见 A 审计 P2）。"""
    return tz_now().strftime("%Y%m%d_%H%M%S")

# 停牌判定（唯一口径；与 incremental._normalize_bars 的 pandas 实现等价）
SUSPEND_PREDICATE = "(volume IS NULL OR volume<=0) AND open=close"
# 只补"未知"的参考价，绝不覆盖已知值
LIMIT_MISSING_PREDICATE = "(limit_up IS NULL OR limit_down IS NULL)"


# ---------------------------------------------------------------------------
# 连接
# ---------------------------------------------------------------------------
def open_ro(db_path: str | pathlib.Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{pathlib.Path(db_path).as_posix()}?mode=ro", uri=True,
                          timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout=30000")
    return con


def open_rw(db_path: str | pathlib.Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(db_path), timeout=30, isolation_level=None)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout=30000")
    return con


# ---------------------------------------------------------------------------
# 扫描（只读）
# ---------------------------------------------------------------------------
def scan_suspension(con: sqlite3.Connection, dv: str) -> dict:
    """待标记停牌的行数/股票数。"""
    r = con.execute(
        f"SELECT COUNT(*) n, COUNT(DISTINCT symbol) ns FROM daily_bar "
        f"WHERE data_version=? AND suspended=0 AND {SUSPEND_PREDICATE}", (dv,)).fetchone()
    cur = con.execute(
        f"SELECT COUNT(*) n, COUNT(DISTINCT symbol) ns FROM daily_bar "
        f"WHERE data_version=? AND suspended=1", (dv,)).fetchone()
    return {"candidates": int(r["n"]), "symbols": int(r["ns"]),
            "already_marked": int(cur["n"])}


def scan_limits(con: sqlite3.Connection, dv: str) -> dict:
    """待补参考价的行数/股票数。"""
    r = con.execute(
        f"SELECT COUNT(*) n, SUM(limit_up IS NULL) lu, SUM(limit_down IS NULL) ld "
        f"FROM daily_bar WHERE data_version=? AND {LIMIT_MISSING_PREDICATE}", (dv,)).fetchone()
    s = con.execute(
        f"SELECT COUNT(DISTINCT symbol) ns FROM daily_bar "
        f"WHERE data_version=? AND {LIMIT_MISSING_PREDICATE}", (dv,)).fetchone()
    return {"candidates": int(r["n"]), "limit_up_null": int(r["lu"] or 0),
            "limit_down_null": int(r["ld"] or 0), "symbols": int(s["ns"])}


# ---------------------------------------------------------------------------
# 回填：停牌
# ---------------------------------------------------------------------------
def backfill_suspended(db_path, dv: str, *, chunk_rows: int = 800_000,
                       dry_run: bool = False, backup: bool = True,
                       max_rows: int | None = None, log=print) -> dict:
    """把 `SUSPEND_PREDICATE` 成立且 suspended=0 的行标记为 1。

    分块：按 rowid 区间推进，每块一个 `BEGIN IMMEDIATE` 短事务。
    `max_rows` 限制本次最多改多少行（限额验证用）。
    """
    ro = open_ro(db_path)
    try:
        st = scan_suspension(ro, dv)
        if dry_run or st["candidates"] == 0:
            log(f"[susp] 待标记 {st['candidates']} 行 / {st['symbols']} 只"
                f"（已标记 {st['already_marked']} 行）"
                + ("；dry-run 未写入" if dry_run else ""))
            return {**st, "updated": 0, "chunks": 0}
        rowid_min, rowid_max = ro.execute(
            "SELECT MIN(rowid) a, MAX(rowid) b FROM daily_bar").fetchone()
    finally:
        ro.close()

    ts = _stamp()
    bak = f"daily_bar_bak_{ts}_susp"
    rw = open_rw(db_path)
    updated = chunks = 0
    try:
        if backup:
            rw.execute(f"DROP TABLE IF EXISTS {bak}")
            rw.execute(
                f"CREATE TABLE {bak} AS SELECT rowid AS rid, symbol, trade_date, "
                f"data_version, suspended FROM daily_bar "
                f"WHERE data_version=? AND suspended=0 AND {SUSPEND_PREDICATE}", (dv,))
            n_bak = rw.execute(f"SELECT COUNT(*) FROM {bak}").fetchone()[0]
            log(f"[susp] 备份 {n_bak} 行 → {bak}")
        for lo in range(int(rowid_min), int(rowid_max) + 1, chunk_rows):
            if max_rows is not None and updated >= max_rows:
                break
            hi = lo + chunk_rows - 1
            limit_sql = ""
            params: list = [dv, lo, hi]
            if max_rows is not None:
                limit_sql = " LIMIT ?"
                params.append(max_rows - updated)
            rw.execute("BEGIN IMMEDIATE")
            try:
                cur = rw.execute(
                    f"UPDATE daily_bar SET suspended=1 WHERE rowid IN ("
                    f"  SELECT rowid FROM daily_bar WHERE data_version=? AND rowid BETWEEN ? AND ?"
                    f"  AND suspended=0 AND {SUSPEND_PREDICATE}{limit_sql})", params)
                n = cur.rowcount
                rw.execute("COMMIT")
            except BaseException:
                rw.execute("ROLLBACK")
                raise
            updated += max(0, n)
            chunks += 1
        log(f"[susp] 已标记 {updated} 行（{chunks} 块）")
    finally:
        rw.close()
    return {"updated": updated, "chunks": chunks, "backup_table": bak if backup else None}


# ---------------------------------------------------------------------------
# 回填：涨跌停参考价
# ---------------------------------------------------------------------------
def _limit_rows_for_symbols(ro: sqlite3.Connection, dv: str,
                            symbols: list[str],
                            missing_only: bool = True) -> list[dict]:
    """取一批 symbol 的"缺参考价"行，并带上同 symbol 上一条 close 作昨收。

    先在整个 symbol 历史上算 `LAG`，再在外层筛缺失行 —— 保证昨收正确，
    同时只把需要的 ~40k 行带进内存。
    """
    ph = ",".join("?" * len(symbols))
    where = "" if not missing_only else " WHERE limit_up IS NULL OR limit_down IS NULL"
    rows = ro.execute(
        f"SELECT symbol, trade_date, close, high, low, limit_up, limit_down, prev FROM ("
        f"  SELECT symbol, trade_date, close, high, low, limit_up, limit_down,"
        f"         LAG(close) OVER (PARTITION BY symbol ORDER BY trade_date) AS prev"
        f"  FROM daily_bar WHERE data_version=? AND symbol IN ({ph})"
        f")" + where, (dv, *symbols)).fetchall()
    return [dict(r) for r in rows]


def derive_limit_prices(row: dict, is_st: bool) -> tuple[float | None, float | None]:
    """单行推导涨跌停参考价（含 bracket 自校验）。返回 (limit_up, limit_down)。

    与 `incremental._normalize_bars` 同语义：昨收缺失 / 昨收非正 / 参考价被当日
    `[low, high]` 证伪 → 返回 (None, None)（保持 NULL，不下发错误值）。
    """
    prev = row.get("prev")
    if prev is None or not prev or float(prev) <= 0:
        return None, None
    ratio = price_limit_ratio(str(row["symbol"]), is_st=is_st)
    lu = round(float(prev) * (1 + ratio), 2)
    ld = round(float(prev) * (1 - ratio), 2)
    hi = row.get("high")
    lo = row.get("low")
    if hi is not None and float(hi) > lu + 0.01:
        return None, None
    if lo is not None and float(lo) < ld - 0.01:
        return None, None
    return lu, ld


def backfill_limits(db_path, dv: str, *, chunk_symbols: int = 200,
                    dry_run: bool = False, backup: bool = True,
                    max_symbols: int | None = None, log=print,
                    symbols: list[str] | None = None,
                    overwrite: bool = False,
                    tag: str = "limit") -> dict:
    """补/重算 `limit_up`/`limit_down`。

    默认语义（`overwrite=False`）：只补 NULL 行，**COALESCE 不覆盖已知值**。
    `overwrite=True`（配合 `symbols=` 使用）：连已知值一起重写 —— 用于纠正
    "按错误档位落库"的历史数据（北交所 10%→30%，见 `--fix-bse`）。此时被证伪
    （bracket 不过）的行**保持原值**，不会被清成 NULL。
    """
    ro = open_ro(db_path)
    try:
        st = scan_limits(ro, dv)
        if symbols is not None:
            cand_desc = f"指定 {len(symbols)} 只（overwrite={overwrite}）"
        else:
            cand_desc = (f"待补 {st['candidates']} 行 / {st['symbols']} 只"
                         f"（limit_up NULL {st['limit_up_null']}，"
                         f"limit_down NULL {st['limit_down_null']}）")
        if dry_run or (symbols is None and st["candidates"] == 0):
            log(f"[{tag}] {cand_desc}" + ("；dry-run 未写入" if dry_run else ""))
            return {**st, "updated": 0, "skipped_unfalsifiable": 0, "chunks": 0}
        st_syms = {r["symbol"] for r in ro.execute(
            "SELECT symbol FROM instrument WHERE is_st=1")}
        syms = symbols if symbols is not None else [
            r["symbol"] for r in ro.execute(
                f"SELECT DISTINCT symbol FROM daily_bar WHERE data_version=? "
                f"AND {LIMIT_MISSING_PREDICATE} ORDER BY symbol", (dv,))]
    finally:
        ro.close()

    if max_symbols is not None:
        syms = syms[:max_symbols]
    ts = _stamp()
    bak = f"daily_bar_bak_{ts}_{tag}"
    rw = open_rw(db_path)
    ro = open_ro(db_path)
    updated = skipped = chunks = 0
    try:
        if backup:
            rw.execute(f"DROP TABLE IF EXISTS {bak}")
            rw.execute(
                f"CREATE TABLE {bak} (rid INTEGER PRIMARY KEY, symbol TEXT, trade_date TEXT,"
                f" data_version TEXT, limit_up REAL, limit_down REAL)")
            log(f"[{tag}] 备份表已建 → {bak}")
        try:
            for i in range(0, len(syms), chunk_symbols):
                ch = syms[i:i + chunk_symbols]
                rows = _limit_rows_for_symbols(ro, dv, ch, missing_only=not overwrite)
                updates: list[tuple] = []
                for r in rows:
                    lu, ld = derive_limit_prices(r, str(r["symbol"]) in st_syms)
                    if lu is None and ld is None:
                        skipped += 1
                        continue
                    updates.append((lu, ld, r["symbol"], r["trade_date"]))
                if not updates:
                    continue
                rw.execute("BEGIN IMMEDIATE")
                try:
                    if backup:
                        # 先取 rowid 并落备份，再按 rowid 更新（精确、可回滚）
                        rid_rows = []
                        for lu, ld, sym, td in updates:
                            rid = rw.execute(
                                "SELECT rowid FROM daily_bar WHERE symbol=? AND trade_date=? "
                                "AND data_version=?", (sym, td, dv)).fetchone()
                            if rid is not None:
                                rid_rows.append((rid[0], sym, td))
                        if rid_rows:
                            rw.executemany(
                                f"INSERT OR REPLACE INTO {bak}"
                                f"(rid, symbol, trade_date, data_version, limit_up, limit_down)"
                                f" SELECT rowid, symbol, trade_date, data_version,"
                                f" limit_up, limit_down FROM daily_bar WHERE rowid=?",
                                [(r[0],) for r in rid_rows])
                    if overwrite:
                        upd_sql = ("UPDATE daily_bar SET limit_up=?, limit_down=? "
                                   "WHERE symbol=? AND trade_date=? AND data_version=?")
                    else:
                        upd_sql = ("UPDATE daily_bar SET limit_up=COALESCE(limit_up,?), "
                                   "limit_down=COALESCE(limit_down,?) "
                                   "WHERE symbol=? AND trade_date=? AND data_version=?")
                    rw.executemany(upd_sql,
                                   [(u[0], u[1], u[2], u[3], dv) for u in updates])
                    rw.execute("COMMIT")
                except BaseException:
                    rw.execute("ROLLBACK")
                    raise
                updated += len(updates)
                chunks += 1
                log(f"[{tag}] 进度 {min(i + chunk_symbols, len(syms))}/{len(syms)} 只，"
                    f"已写 {updated} 行，跳过（不可证伪）{skipped} 行")
        finally:
            pass
    finally:
        ro.close()
        rw.close()
    return {"updated": updated, "skipped_unfalsifiable": skipped, "chunks": chunks,
            "backup_table": bak if backup else None, "symbols": len(syms)}


# ---------------------------------------------------------------------------
# 回滚提示
# ---------------------------------------------------------------------------
def rollback_sql(backup_table: str, column: str) -> str:
    """生成回滚 SQL（人工执行）：把 column 还原成备份里的值。"""
    return (f"UPDATE daily_bar SET {column}=("
            f"SELECT b.{column} FROM {backup_table} b WHERE b.rid=daily_bar.rowid) "
            f"WHERE rowid IN (SELECT rid FROM {backup_table});")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None, help="库路径（缺省取 config）")
    ap.add_argument("--data-version", default=None)
    ap.add_argument("--dry-run", action="store_true", help="只统计不写入")
    ap.add_argument("--only", choices=("susp", "limit"), default=None)
    ap.add_argument("--no-backup", action="store_true", help="跳过备份（不推荐）")
    ap.add_argument("--chunk-rows", type=int, default=800_000)
    ap.add_argument("--chunk-symbols", type=int, default=200)
    ap.add_argument("--max-rows", type=int, default=None, help="停牌本次最多改多少行")
    ap.add_argument("--limit-symbols", type=int, default=None, help="参考价本次最多处理多少只")
    ap.add_argument("--fix-bse", action="store_true",
                    help="按 30% 档**重写**北交所（430/83x/87x/920）全历史参考价"
                         "（会覆盖已有值；bracket 不过的行保持原值）")
    args = ap.parse_args()

    if args.db:
        db = pathlib.Path(args.db)
    else:
        from aiq.config import load_config
        cfg = load_config()
        db = pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"]
    dv = args.data_version or registry.current_data_version()
    if not db.exists():
        print(f"库不存在: {db}")
        return 2
    print(f"目标库: {db}（data_version={dv}，{db.stat().st_size / 1e9:.2f} GB）")

    backup = not args.no_backup
    out: dict = {}
    if args.fix_bse:
        # 北交所历史参考价按旧 10% 档落库（A 审计 P0-1），用 30% 重写。
        # 只挑北交所代码，其它行一律不动；bracket 不过的保持原值。
        from aiq.common.constants import is_bse_market
        ro = open_ro(db)
        try:
            bse = [r["symbol"] for r in ro.execute(
                "SELECT DISTINCT symbol FROM daily_bar WHERE data_version=? "
                "AND (symbol LIKE '920%' OR symbol LIKE '83%' OR symbol LIKE '87%' "
                "OR symbol LIKE '430%') ORDER BY symbol", (dv,))]
        finally:
            ro.close()
        bse = [s for s in bse if is_bse_market(s)]
        out["bse"] = backfill_limits(
            db, dv, chunk_symbols=args.chunk_symbols, dry_run=args.dry_run,
            backup=backup, symbols=bse, overwrite=True, tag="bse")
        if not args.dry_run and out["bse"].get("backup_table"):
            for col in ("limit_up", "limit_down"):
                print(f"回滚提示（bse/{col}）：{rollback_sql(out['bse']['backup_table'], col)}")
        return 0
    if args.only in (None, "susp"):
        out["susp"] = backfill_suspended(
            db, dv, chunk_rows=args.chunk_rows, dry_run=args.dry_run,
            backup=backup, max_rows=args.max_rows)
    if args.only in (None, "limit"):
        out["limit"] = backfill_limits(
            db, dv, chunk_symbols=args.chunk_symbols, dry_run=args.dry_run,
            backup=backup, max_symbols=args.limit_symbols)

    if not args.dry_run:
        for k, v in out.items():
            if v.get("backup_table"):
                print(f"回滚提示（{k}）：{rollback_sql(v['backup_table'], 'suspended' if k == 'susp' else 'limit_up')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
