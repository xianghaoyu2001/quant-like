# -*- coding: utf-8 -*-
"""T4 行业暴露探针：只读生产库，检查 max_industry_frac 是否在实盘生效。

口径：
- 持仓市值 = paper_position.qty × 最近收盘（daily_bar 最新 trade_date）
- 新买名义 = recommendation.target_qty × ref_price（当日 buy）
- 行业占比 = 行业市值 / 该轨持仓总市值（与 enforce_portfolio_caps 的 total_val 口径一致：
  **不含现金**；同时另算含现金口径作为对照）
"""
import sqlite3
import sys
from collections import defaultdict

DB = r"E:\aiq-portable\data\aiq.db"


def main() -> int:
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row

    print("=== schema ===")
    for t in ("signal", "recommendation", "paper_position", "prediction", "cycle_log"):
        cols = [r["name"] for r in c.execute(f'PRAGMA table_info("{t}")')]
        print(f"{t}: {cols}")

    print("\n=== counts / ranges ===")
    for t in ("signal", "recommendation", "prediction", "paper_position", "cycle_log"):
        try:
            n = c.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
            print(f"{t:16s} n={n}")
        except Exception as e:  # noqa: BLE001
            print(t, "ERR", e)

    print("\n=== signal by profile ===")
    for r in c.execute("SELECT profile, COUNT(*) n, MIN(ts) lo, MAX(ts) hi "
                       "FROM signal GROUP BY profile"):
        print("  ", dict(r))

    print("\n=== recommendation by profile/action ===")
    for r in c.execute("SELECT profile, action, COUNT(*) n, MIN(ts) lo, MAX(ts) hi "
                       "FROM recommendation GROUP BY profile, action"):
        print("  ", dict(r))

    print("\n=== paper_position ===")
    try:
        for r in c.execute("SELECT * FROM paper_position"):
            print("  ", dict(r))
    except Exception as e:  # noqa: BLE001
        print("  ERR", e)

    print("\n=== last close per symbol (sample) ===")
    mx = c.execute("SELECT MAX(trade_date) FROM daily_bar").fetchone()[0]
    print("  daily_bar max trade_date =", mx)

    print("\n=== max_industry_frac 生效性：逐 decision-day 行业占比 ===")
    # 用 recommendation 的 buy 行（target_qty × ref_price）当"新增买入名义"，
    # 加上 paper_position（当前快照）作为持仓，按 轨道+行业 聚合。
    # 注：recommendation 是历史流水，paper_position 只有当前快照，
    # 所以这里做两件事：
    #   A) 只按 recommendation 的 buys（同 cycle）算"候选行业集中度"
    #   B) 按 paper_position 当前持仓算"持仓行业集中度"
    rows = list(c.execute(
        "SELECT cycle_id, ts, symbol, action, ref_price, target_qty, profile "
        "FROM recommendation WHERE action='buy' ORDER BY ts"))
    print(f"  buy rows={len(rows)}")
    by_cycle = defaultdict(list)
    for r in rows:
        by_cycle[(r["profile"], r["cycle_id"], r["ts"][:10])].append(r)
    over = 0
    for key, rs in sorted(by_cycle.items())[-12:]:
        notional = defaultdict(float)
        tot = 0.0
        for r in rs:
            q = (r["target_qty"] or 0) * (r["ref_price"] or 0)
            notional[r["symbol"]] = q
            tot += q
        print(f"  {key}: buys={len(rs)} notional={tot:,.0f}")
    c.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
