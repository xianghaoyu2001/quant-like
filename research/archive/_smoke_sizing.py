# -*- coding: utf-8 -*-
"""Verify per-track effective sizing across regimes (read-only)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config
from aiq.profiles import profile_cfg, profile_names, profile_spec
from aiq.signals.regime import regime_params

cfg = load_config()
print("profiles:", profile_names(cfg))
for n in profile_names(cfg):
    pc = profile_cfg(cfg, n)
    spec = profile_spec(cfg, n)
    cap = pc["paper"]["initial_capital"]
    print(f"\n=== {n} ({spec['label']}) capital={cap:,.0f}")
    for regime in ("bull", "neutral", "bear"):
        rp = regime_params(pc, regime)
        pf = rp["position_frac"]
        mp = rp["max_positions"]
        invested = pf * mp
        print(f"  {regime:8s} position_frac={pf:.2f} max_positions={mp} "
              f"→ 理论上限仓位 {invested:.0%}  单只 {cap*pf:,.0f} 元")
    print(f"  signals: top_k={pc['signals']['top_k_recommend']} "
          f"board_pool_normalize={pc['signals']['board_pool_normalize']} "
          f"max_star_frac={pc['signals']['max_star_frac']} max_drop={pc['signals']['max_drop']}")
    print(f"  risk: max_positions={pc['risk_rules']['max_positions']} "
          f"stop_loss={pc['risk_rules']['stop_loss_pct']} "
          f"trailing={pc['risk_rules']['trailing_stop_pct']} "
          f"ma={pc['risk_rules']['ma_stop_period']} "
          f"time_stop={pc['risk_rules']['time_stop_days']}")

print("\n=== 配置校验")
from aiq.config_schema import AppConfig
raw = load_config()
try:
    AppConfig(**raw)
    print("AppConfig 校验通过")
except Exception as e:
    print("AppConfig 校验失败:", e)
