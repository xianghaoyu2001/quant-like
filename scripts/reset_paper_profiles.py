# -*- coding: utf-8 -*-
"""重置分轨模拟盘（2026-10-23 事故修复）。

## 为什么需要它

`aiq/paper/account.py` 的四个持久化方法（`_persist_positions` / `_save_account` /
`record_trade` / `mark_to_market`）在双轨改造时漏改，仍在走单轨逻辑，导致 09:35 /
10:35 两个实盘周期：
- 科创板 2 只持仓被主板账户的"全表重写"删掉；
- 主板把现金写进 `WHERE id=1`（科创板那行）→ 科创现金 300,000 变成 452,062；
- `paper_trade` / `paper_position` 的 profile 全 NULL，`paper_equity` 记成 legacy。

代码已修（并加了回归测试 `tests/test_paper_profile_isolation.py`）。
但残留账本内部已经不自洽，重算不如重置——模拟盘本来就是质量跟踪工具，
今天又是新系统的第一天，重置后从下一个周期重新建模更干净。

**旧数据不删**：先把四张表归档成 `*_badmix_<ts>`，事后可查。

用法：
    $env:AIQ_CONFIG='E:\\aiq-portable\\config\\config.yaml'
    $env:AIQ_ENV='E:\\aiq-portable\\.env'
    python scripts/reset_paper_profiles.py --dry-run
    python scripts/reset_paper_profiles.py --yes
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

TABLES = ("paper_account", "paper_position", "paper_trade", "paper_equity")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true", help="确认执行（少了这一步只打印计划）")
    args = ap.parse_args()

    from aiq.config import load_config
    from aiq.profiles import profile_names, profile_spec

    cfg = load_config()
    db = str(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    names = profile_names(cfg)
    caps = {n: float(profile_spec(cfg, n).get("initial_capital")
                     or cfg["paper"]["initial_capital"]) for n in names}
    print(f"DB: {db}")
    print(f"启用轨: {names}  初始资金: {caps}")
    if args.dry_run or not args.yes:
        print("\n[未执行] 这是计划；确认请加 --yes")
        return 0

    con = sqlite3.connect(db)
    con.text_factory = lambda b: b.decode("utf-8", "replace")
    cur = con.cursor()
    suffix = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("\n1) 归档现有账本（保留证据）")
    for t in TABLES:
        new = f"{t}_badmix_{suffix}"
        n = cur.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
        cur.execute(f'ALTER TABLE "{t}" RENAME TO "{new}"')
        # 用完全相同的 DDL 重建（有 profile 列、paper_equity 主键含 profile）
        if t == "paper_account":
            cur.execute("CREATE TABLE paper_account (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "name TEXT, cash REAL, market_value REAL, total_asset REAL, "
                        "updated_at TEXT, profile TEXT)")
        elif t == "paper_position":
            cur.execute("CREATE TABLE paper_position (symbol TEXT PRIMARY KEY, qty INTEGER, "
                        "available_qty INTEGER, avg_cost REAL, last_price REAL, "
                        "realized_pnl REAL, buy_date TEXT, peak_price REAL, profile TEXT)")
        elif t == "paper_trade":
            cur.execute("CREATE TABLE paper_trade (trade_id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "ts TEXT, symbol TEXT, side TEXT, price REAL, qty INTEGER, fee REAL, "
                        "cash_after REAL, realized_pnl REAL, cycle_id TEXT, profile TEXT)")
        else:
            cur.execute("CREATE TABLE paper_equity (ts TEXT NOT NULL, cash REAL, "
                        "market_value REAL, total_asset REAL, profile TEXT NOT NULL "
                        "DEFAULT 'legacy', PRIMARY KEY(ts, profile))")
        print(f"   {t}（{n} 行）→ {new}，已重建空表")

    print("\n2) 按轨重置账户")
    for n in names:
        spec = profile_spec(cfg, n)
        cur.execute(
            "INSERT INTO paper_account(profile, name, cash, market_value, total_asset, "
            "updated_at) VALUES(?,?,?,0,?,?)",
            (n, str(spec.get("account_name") or f"模拟盘-{n}"), caps[n], caps[n],
             datetime.now().isoformat()))
        print(f"   {n}: {spec.get('account_name')} 现金 {caps[n]:,.0f}")

    print("\n3) 清理分轨 app_state 键（结算日/熔断）")
    for k in ("paper_last_settle", "circuit_breaker_date"):
        cur.execute("DELETE FROM app_state WHERE k=?", (k,))
        for n in names:
            cur.execute("DELETE FROM app_state WHERE k=?", (f"{k}:{n}",))
    print("   已清理")

    con.commit()
    print("\n== 重置后状态")
    for r in cur.execute("SELECT id, profile, name, cash, total_asset FROM paper_account "
                         "ORDER BY id"):
        print("  ", r)
    for t in TABLES[1:]:
        n = cur.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
        print(f"   {t}: {n} 行")
    con.close()
    print("\n完成。下一个周期会按新的分轨账本重新建仓。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
