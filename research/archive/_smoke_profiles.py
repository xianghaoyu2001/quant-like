# -*- coding: utf-8 -*-
"""Smoke test: profiles module behaviour on the real config (no DB writes)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config
from aiq.profiles import (filter_symbols, is_legacy, profile_cfg, profile_names,
                          profile_of_symbol, profile_spec, split_universe,
                          union_boards)

cfg = load_config()
print("is_legacy:", is_legacy(cfg))
print("profile_names:", profile_names(cfg))
print("union_boards:", union_boards(cfg))

for n in profile_names(cfg):
    spec = profile_spec(cfg, n)
    pc = profile_cfg(cfg, n)
    print(f"\n--- {n}: label={spec['label']} boards={spec['boards']}")
    print(f"    account={pc['paper'].get('account_name')} capital={pc['paper'].get('initial_capital')}")
    print(f"    signals.top_k={pc['signals'].get('top_k_recommend')} "
          f"board_pool_normalize={pc['signals'].get('board_pool_normalize')} "
          f"max_star_frac={pc['signals'].get('max_star_frac')}")
    print(f"    risk.max_positions={pc['risk_rules'].get('max_positions')} "
          f"stop_loss={pc['risk_rules'].get('stop_loss_pct')} "
          f"ma={pc['risk_rules'].get('ma_stop_period')} "
          f"time_stop={pc['risk_rules'].get('time_stop_days')}")
    print(f"    ml.label_min_group={pc['ml'].get('label_min_group')} "
          f"label_h={pc['ml'].get('label_h')}")

print("\n== 归属判定")
for s in ("688001", "689009", "600000", "000001", "300750", "301636", "920001"):
    print(f"  {s} -> {profile_of_symbol(s, cfg)}")

print("\n== 并集拆分")
uni = ["688001", "689009", "600000", "000001", "300750", "301636"]
print(" ", split_universe(uni, cfg))

print("\n== 过滤")
for n in profile_names(cfg):
    print(f"  {n}: {filter_symbols(uni, cfg, n)}")

# 断言：两轨并集 == 全集，且互不相交
buckets = split_universe(uni, cfg)
allb = [s for v in buckets.values() for s in v]
assert sorted(allb) == sorted(uni), (allb, uni)
sets = [set(v) for v in buckets.values()]
for i in range(len(sets)):
    for j in range(i + 1, len(sets)):
        assert not (sets[i] & sets[j]), "轨间不应相交"
print("\nASSERT OK: 并集完整且互不相交")
