# -*- coding: utf-8 -*-
"""T4 探针 2：max_industry_frac / 行业配额 是否真的在实盘触发。

证据来源（只读）：
1. signal.reasons 里的否决文案（enforce_portfolio_caps 写 "…超上限…"，
   enforce_topk_industry_cap 写 "行业分散：… 配额 … 已满"）→ 触发次数。
2. 每 cycle 的 buy 行按行业分组 → 是否有同行业多只同时放行（绕过）。
3. paper 账户/成交历史（若有）→ 重构每日持仓行业占比。
"""
import sqlite3
import sys
from collections import Counter, defaultdict

DB = r"E:\aiq-portable\data\aiq.db"


def main() -> int:
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row

    tables = [r["name"] for r in c.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    print("tables:", tables)

    # 行业映射表
    for t in tables:
        if "industr" in t.lower():
            cols = [r["name"] for r in c.execute(f'PRAGMA table_info("{t}")')]
            n = c.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
            print(f"\n{t}: n={n} cols={cols}")

    print("\n=== 否决文案触发次数（signal.reasons）===")
    for pat, label in (("%超上限%", "portfolio_caps 行业超上限"),
                       ("%行业分散%", "topk 行业配额已满"),
                       ("%持仓数已达上限%", "持仓数上限"),
                       ("%趋势%", "趋势过滤"),
                       ("%利空%", "利空")):
        rows = list(c.execute(
            "SELECT profile, COUNT(*) n FROM signal WHERE reasons LIKE ? "
            "GROUP BY profile", (pat,)))
        print(f"  {label:24s}", {r["profile"]: r["n"] for r in rows} or "无")

    print("\n=== 同 cycle 同行业 buy>1（潜在绕过）===")
    ind_map = {}
    try:
        for r in c.execute('SELECT symbol, industry FROM industry'):
            ind_map[str(r["symbol"]).zfill(6)] = r["industry"]
    except Exception as e:  # noqa: BLE001
        print("  industry 表不可用:", e)
    print(f"  industry map n={len(ind_map)}")

    rows = list(c.execute(
        "SELECT cycle_id, ts, profile, symbol, target_qty, ref_price "
        "FROM recommendation WHERE action='buy' ORDER BY ts"))
    per = defaultdict(list)
    for r in rows:
        per[(r["profile"], r["cycle_id"])].append((str(r["symbol"]).zfill(6),
                                                   r["target_qty"] or 0,
                                                   r["ref_price"] or 0))
    bad = []
    for (pf, cyc), xs in per.items():
        cnt = Counter(ind_map.get(s, "?") for s, _q, _p in xs)
        dup = {k: v for k, v in cnt.items() if v > 1}
        if dup:
            bad.append((cyc, pf, dup, xs))
    print(f"  同行业多只买入的 cycle 数: {len(bad)} / {len(per)}")
    for cyc, pf, dup, xs in bad[:10]:
        print(f"    {cyc} [{pf}] dup={dup}")
        for s, q, p in xs:
            print(f"        {s} {ind_map.get(s,'?')} qty={q:.0f} px={p} notional={q*p:,.0f}")

    print("\n=== 当前持仓（含 profile）+ 行业 ===")
    mx = c.execute("SELECT MAX(trade_date) FROM daily_bar").fetchone()[0]
    px = {r["symbol"]: r["close"] for r in c.execute(
        "SELECT symbol, close FROM daily_bar WHERE trade_date=?", (mx,))}
    pos = list(c.execute("SELECT * FROM paper_position"))
    tot = 0.0
    indv = defaultdict(float)
    for p in pos:
        s = str(p["symbol"]).zfill(6)
        v = (p["qty"] or 0) * (px.get(s) or p["last_price"] or p["avg_cost"] or 0)
        tot += v
        indv[(p["profile"], ind_map.get(s, "?"))] += v
        print(f"  {p['profile']:5s} {s} {ind_map.get(s,'?'):12s} qty={p['qty']} "
              f"value={v:,.0f} share={v:,.0%}")
    print(f"  total holdings value={tot:,.0f}")

    print("\n=== 近 5 个决策日 signal 里 buy 的行业分布 ===")
    days = [r[0] for r in c.execute(
        "SELECT DISTINCT substr(ts,1,10) d FROM recommendation ORDER BY d DESC LIMIT 5")]
    for d in days:
        for pf in ("star", "main"):
            rows = list(c.execute(
                "SELECT symbol, target_qty, ref_price FROM recommendation "
                "WHERE action='buy' AND profile=? AND substr(ts,1,10)=?", (pf, d)))
            if not rows:
                continue
            notional = defaultdict(float)
            tot = 0.0
            for r in rows:
                s = str(r["symbol"]).zfill(6)
                v = (r["target_qty"] or 0) * (r["ref_price"] or 0)
                notional[ind_map.get(s, "?")] += v
                tot += v
            shar = {k: f"{v/max(tot,1):.0%}" for k, v in notional.items()}
            print(f"  {d} [{pf}] buys={len(rows)} notional={tot:,.0f} ind_share={shar}")
    c.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
