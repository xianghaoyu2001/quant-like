# -*- coding: utf-8 -*-
"""账本对账（只读）：为什么 star 现金 452k / main 市值 0 / profile 全 NULL。"""
import sqlite3

DB = r"E:\aiq-portable\data\aiq.db"
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
con.text_factory = lambda b: b.decode("utf-8", "replace")
cur = con.cursor()


def cols(t):
    return [(r[1], r[2]) for r in cur.execute(f'PRAGMA table_info("{t}")')]


print("== 表结构（确认 profile 列在不在）")
for t in ("paper_account", "paper_position", "paper_trade", "paper_equity"):
    cs = cols(t)
    has = "profile" in [c[0] for c in cs]
    pk = [r[1] for r in cur.execute(f'PRAGMA table_info("{t}")') if r[5]]
    print(f"  {t:16s} profile列={has}  PK={pk}")

print("\n== paper_account 全字段")
for r in cur.execute("SELECT * FROM paper_account ORDER BY id"):
    print("  ", r)

print("\n== paper_trade 今日（含 fee/cash_after/profile）")
for r in cur.execute("SELECT trade_id, substr(ts,12,5), symbol, side, price, qty, fee, "
                     "cash_after, profile FROM paper_trade WHERE ts>='2026-10-23' "
                     "ORDER BY trade_id"):
    print("  ", r)

print("\n== paper_position 全字段")
for r in cur.execute("SELECT * FROM paper_position ORDER BY symbol"):
    print("  ", r)

print("\n== paper_equity 今日")
for r in cur.execute("SELECT * FROM paper_equity WHERE ts>='2026-10-23' ORDER BY ts"):
    print("  ", r)

print("\n== 今日各轨现金流水推算")
for pf in ("star", "main"):
    rows = list(cur.execute(
        "SELECT side, price, qty FROM paper_trade WHERE ts>='2026-10-23' "
        "AND profile IS ?", (pf,)))
    buy = sum(r[1] * r[2] for r in rows if r[0] == "buy")
    sell = sum(r[1] * r[2] for r in rows if r[0] == "sell")
    print(f"  profile={pf}: {len(rows)} 笔  买入额 {buy:,.0f} 卖出额 {sell:,.0f}")
rows = list(cur.execute("SELECT side, price, qty FROM paper_trade WHERE ts>='2026-10-23' "
                        "AND profile IS NULL"))
print(f"  profile=NULL: {len(rows)} 笔  "
      f"买入额 {sum(r[1]*r[2] for r in rows):,.0f}")

print("\n== app_state 分轨键")
for r in cur.execute("SELECT k, v FROM app_state ORDER BY k"):
    print("  ", r)
con.close()
