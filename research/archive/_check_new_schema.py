# -*- coding: utf-8 -*-
"""验证新库 schema 已含 profile 列 + paper_equity 主键含 profile（2026-10-23）。"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aiq.data.sqlite_store import SqliteStore

d = tempfile.mkdtemp()
st = SqliteStore(os.path.join(d, "t.db"))
print("== 新建库 schema")
ok = True
for t in ("signal", "recommendation", "prediction", "paper_account",
          "paper_position", "paper_trade", "paper_equity", "cycle_log",
          "backtest_run", "model_registry"):
    cols = [r["name"] for r in st.query(f"PRAGMA table_info({t})")]
    pk = [r["name"] for r in st.query(f"PRAGMA table_info({t})") if r["pk"]]
    has = "profile" in cols
    print(f"  {t:16s} profile={has}  pk={pk}")
    if not has:
        ok = False
if [r["name"] for r in st.query("PRAGMA table_info(paper_equity)") if r["pk"]] != ["ts", "profile"]:
    ok = False
    print("  !! paper_equity 主键不是 (ts, profile)")

print("\n== 两轨同刻写权益（旧 schema 会只剩 1 行）")
for pf in ("star", "main"):
    st.execute("INSERT OR REPLACE INTO paper_equity(ts,cash,market_value,total_asset,profile) "
               "VALUES(?,?,?,?,?)", ("2026-10-23T13:00:00", 300000.0, 0.0, 300000.0, pf))
n = st.query("SELECT COUNT(*) c FROM paper_equity")[0]["c"]
print(f"  权益行数 = {n}（期望 2）")
if n != 2:
    ok = False

print("\n== 索引")
idx = {r["name"] for r in st.query(
    "SELECT name FROM sqlite_master WHERE type='index'")}
for want in ("idx_daily_bar_date", "idx_daily_val_date", "idx_signal_profile_ts",
             "idx_reco_profile_ts", "idx_model_profile"):
    print(f"  {want:24s} {'✓' if want in idx else '✗'}")
    if want not in idx:
        ok = False

print("\nRESULT:", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
