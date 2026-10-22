# -*- coding: utf-8 -*-
"""Validate per-track PaperAccount against the migrated production DB.

Safe: positions are empty after migration, so the persist step is a no-op DELETE.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore
from aiq.paper.account import PaperAccount
from aiq.profiles import profile_cfg, profile_names

cfg = load_config()
store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])

print("== 分轨模拟盘账户")
for name in profile_names(cfg):
    pc = profile_cfg(cfg, name)
    acct = PaperAccount(store, pc, profile=name)
    print(f"  {name:5s} profile={acct.profile:6s} labeled={acct._labeled} "
          f"name={acct.name!r} cash={acct.broker.cash:,.2f} "
          f"positions={len(acct.broker.positions)} "
          f"has_profile_col={acct._has_profile_col}")
    print(f"        state_key(paper_last_settle) = {acct._state_key('paper_last_settle')}")

print("\n== legacy 回退（同一库，不写 profile）")
acct = PaperAccount(store, cfg, profile="legacy")
print(f"  legacy profile={acct.profile} labeled={acct._labeled} "
      f"cash={acct.broker.cash:,.2f} (回退读 id=1)")
print(f"  state_key = {acct._state_key('paper_last_settle')}")

print("\n== 账户表现状")
for r in store.query("SELECT id, profile, name, cash FROM paper_account ORDER BY id"):
    print("  ", dict(r))
store.close() if hasattr(store, "close") else None
