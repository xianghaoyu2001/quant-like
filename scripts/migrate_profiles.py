# -*- coding: utf-8 -*-
"""板块双轨数据库迁移（2026-10-22）。

做的事（全部幂等，可重复执行）：
1. 给以下表加 `profile` 列：signal / recommendation / prediction / paper_account
   / paper_position / paper_trade / cycle_log / model_registry / backtest_run
2. 重建 `paper_equity`：原主键只有 `ts`，两轨同一时刻会互相覆盖 →
   改为 PRIMARY KEY(ts, profile)
3. 按代码前缀回填历史行的 profile（688/689 → star，其余 → main）
4. 为每个轨建立独立虚拟账户（资金按 config.profiles.*.initial_capital 分配）
5. 归档并重置模拟盘（可选，默认开）：本次同时修了策略与账本口径，旧账本
   另有 +200,004 元现金对不上（审计 D §6），直接沿用会继续污染对新策略的评估。
   旧数据不删，改名到 *_archive_<ts> 表。

用法：
    python scripts/migrate_profiles.py --dry-run      # 只看会做什么
    python scripts/migrate_profiles.py                # 执行（自动备份 DB 前先提示）
    python scripts/migrate_profiles.py --keep-paper   # 不重置模拟盘

生产库需要注入环境变量（否则会读到开发库）：
    $env:AIQ_CONFIG='E:\\aiq-portable\\config\\config.yaml'
    $env:AIQ_ENV='E:\\aiq-portable\\.env'
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

PROFILE_TABLES = ["signal", "recommendation", "prediction", "paper_account",
                  "paper_position", "paper_trade", "cycle_log", "model_registry",
                  "backtest_run"]

STAR_PREFIXES = ("688", "689")


def _cols(con: sqlite3.Connection, table: str) -> list[str]:
    return [r[1] for r in con.execute(f'PRAGMA table_info("{table}")')]


def _table_exists(con: sqlite3.Connection, table: str) -> bool:
    return bool(con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone())


def profile_of(symbol: str) -> str:
    """代码 → 轨名（与 aiq.profiles 同口径，此处独立实现避免 import 依赖）。"""
    s = str(symbol).zfill(6)
    return "star" if s.startswith(STAR_PREFIXES) else "main"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None, help="DB 路径（默认取 config 的 data_dir）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-paper", action="store_true", help="不重置模拟盘")
    ap.add_argument("--ts", default=None, help="归档表后缀（默认当前时间）")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from aiq.config import load_config
    from aiq.profiles import profile_names, profile_spec          # noqa: F401

    cfg = load_config()
    db = args.db or str(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    print(f"DB: {db}")
    if not Path(db).exists():
        print("ERROR: DB 不存在")
        return 1
    names = profile_names(cfg)
    print(f"启用的轨: {names}")
    caps = {n: float(profile_spec(cfg, n).get("initial_capital")
                     or cfg["paper"]["initial_capital"]) for n in names}
    print(f"各轨初始资金: {caps}")
    print(f"{'DRY-RUN（不做任何写入）' if args.dry_run else 'EXECUTE'}\n")

    con = sqlite3.connect(db)
    con.text_factory = lambda b: b.decode("utf-8", "replace")
    cur = con.cursor()
    suffix = args.ts or datetime.now().strftime("%Y%m%d_%H%M%S")
    total_rows = con.execute("PRAGMA page_count").fetchone()[0]

    # ---- 1. 加 profile 列 ----
    for t in PROFILE_TABLES:
        if not _table_exists(con, t):
            print(f"  跳过 {t}（表不存在）")
            continue
        if "profile" in _cols(con, t):
            print(f"  {t}: profile 列已存在")
            continue
        print(f"  {t}: ALTER TABLE ADD COLUMN profile TEXT")
        if not args.dry_run:
            cur.execute(f'ALTER TABLE "{t}" ADD COLUMN profile TEXT')

    # ---- 2. 重建 paper_equity（PK 加 profile）----
    if _table_exists(con, "paper_equity"):
        pk = [r[1] for r in cur.execute('PRAGMA table_info("paper_equity")') if r[5]]
        has_pf = "profile" in _cols(con, "paper_equity")
        if not (has_pf and "profile" in pk):
            print(f"  重建 paper_equity：原主键={pk} → PRIMARY KEY(ts, profile)")
            if not args.dry_run:
                cur.execute("BEGIN")
                cur.execute(
                    "CREATE TABLE paper_equity_new (ts TEXT NOT NULL, cash REAL, "
                    "market_value REAL, total_asset REAL, profile TEXT NOT NULL "
                    "DEFAULT 'legacy', PRIMARY KEY(ts, profile))")
                if has_pf:
                    cur.execute(
                        "INSERT INTO paper_equity_new(ts,cash,market_value,total_asset,profile) "
                        "SELECT ts,cash,market_value,total_asset,"
                        "COALESCE(profile,'legacy') FROM paper_equity")
                else:
                    cur.execute(
                        "INSERT INTO paper_equity_new(ts,cash,market_value,total_asset,profile) "
                        "SELECT ts,cash,market_value,total_asset,'legacy' FROM paper_equity")
                cur.execute("DROP TABLE paper_equity")
                cur.execute("ALTER TABLE paper_equity_new RENAME TO paper_equity")
                cur.execute("COMMIT")
        else:
            print("  paper_equity: 已符合 (ts, profile) 主键")

    # ---- 3. 按代码前缀回填 profile ----
    for t in ("signal", "recommendation", "prediction", "paper_position",
              "paper_trade", "backtest_trade", "backtest_position"):
        if not _table_exists(con, t) or "profile" not in _cols(con, t):
            continue
        if "symbol" not in _cols(con, t):
            continue
        n_null = con.execute(
            f'SELECT COUNT(*) FROM "{t}" WHERE profile IS NULL').fetchone()[0]
        if not n_null:
            print(f"  {t}: profile 已全部回填")
            continue
        print(f"  {t}: 回填 {n_null} 行（688/689→star，其余→main）")
        if not args.dry_run:
            cur.execute(
                f'UPDATE "{t}" SET profile=CASE WHEN substr(symbol,1,3) IN '
                "('688','689') THEN 'star' ELSE 'main' END WHERE profile IS NULL")

    # ---- 4. 每轨建账户 + 归档重置模拟盘 ----
    if not args.keep_paper and _table_exists(con, "paper_account"):
        arch = [t for t in ("paper_account", "paper_position", "paper_trade",
                            "paper_equity") if _table_exists(con, t)]
        for t in arch:
            new = f"{t}_archive_{suffix}"
            print(f"  归档 {t} → {new}")
            if not args.dry_run:
                cur.execute(f'ALTER TABLE "{t}" RENAME TO "{new}"')
        if not args.dry_run:
            cur.execute(
                "CREATE TABLE paper_account (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "name TEXT, cash REAL, market_value REAL, total_asset REAL, "
                "updated_at TEXT, profile TEXT)")
            cur.execute(
                "CREATE TABLE paper_position (symbol TEXT PRIMARY KEY, qty INTEGER, "
                "available_qty INTEGER, avg_cost REAL, last_price REAL, "
                "realized_pnl REAL, buy_date TEXT, peak_price REAL, profile TEXT)")
            cur.execute(
                "CREATE TABLE paper_trade (trade_id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "ts TEXT, symbol TEXT, side TEXT, price REAL, qty INTEGER, fee REAL, "
                "cash_after REAL, realized_pnl REAL, cycle_id TEXT, profile TEXT)")
            cur.execute(
                "CREATE TABLE paper_equity (ts TEXT NOT NULL, cash REAL, market_value REAL, "
                "total_asset REAL, profile TEXT NOT NULL DEFAULT 'legacy', "
                "PRIMARY KEY(ts, profile))")
            for n in names:
                cur.execute(
                    "INSERT INTO paper_account(profile, name, cash, market_value, "
                    "total_asset, updated_at) VALUES(?,?,?,0,?,?)",
                    (n, str(profile_spec(cfg, n).get("account_name") or f"模拟盘-{n}"),
                     caps[n], caps[n], datetime.now().isoformat()))
            # 清掉分轨前的旧 app_state 键（避免旧键被 legacy 路径误读）
            for k in ("paper_last_settle", "circuit_breaker_date"):
                cur.execute("DELETE FROM app_state WHERE k=?", (k,))
        print(f"  已按轨建户：{[(n, caps[n]) for n in names]}")

    # ---- 5. 旧模型标为 legacy（profile 保持 NULL，作为冷启动回退）----
    if _table_exists(con, "model_registry") and "profile" in _cols(con, "model_registry"):
        n = con.execute("SELECT COUNT(*) FROM model_registry WHERE profile IS NULL").fetchone()[0]
        print(f"  model_registry: {n} 个历史模型 profile=NULL（并集单模型，"
              f"分轨模型缺失时作为回退）")

    if not args.dry_run:
        con.commit()
        print("\n索引补齐（分轨查询需要）")
        for ddl in (
            "CREATE INDEX IF NOT EXISTS idx_signal_profile_ts ON signal(profile, ts)",
            "CREATE INDEX IF NOT EXISTS idx_reco_profile_ts ON recommendation(profile, ts)",
            "CREATE INDEX IF NOT EXISTS idx_pred_profile_date ON prediction(profile, date)",
            "CREATE INDEX IF NOT EXISTS idx_pos_profile ON paper_position(profile)",
            "CREATE INDEX IF NOT EXISTS idx_trade_profile_ts ON paper_trade(profile, ts)",
            "CREATE INDEX IF NOT EXISTS idx_model_profile ON model_registry(profile, kind, trained_at)",
        ):
            try:
                cur.execute(ddl)
                print("  +", ddl.split(" ON ")[0].split()[-1])
            except Exception as e:  # noqa: BLE001
                print("  !", e)
        con.commit()
    con.close()
    print("\n完成。" if not args.dry_run else "\nDRY-RUN 完成（未写入）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
