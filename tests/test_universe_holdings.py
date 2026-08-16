"""持仓强制入池回归（2026-08-16）：universe 过滤剔除持仓时强制并入。

8-14 生产实证：5/8 持仓不在预测批（收盘总结邮件"无模型分"、
holdings_rebalance_sell 无从比较）。持仓必须始终有模型分。
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from aiq.pipeline.stages._shared import CycleContext
from aiq.pipeline.stages.universe import UniverseStage

CFG = {"universe": {"boards": ["300", "688"], "include_main_board": False,
                    "exclude_st": True, "min_market_cap": 0.0,
                    "min_price": 5.0, "max_price": 500.0}}


def _ctx(store, snapshot):
    return CycleContext(cfg=CFG, store=store, provider=None,
                        now=datetime(2026, 8, 17, 10, 0), cycle_id="t",
                        dry_run=True, force=True, prog=lambda *a, **k: None,
                        snapshot=snapshot)


def _snap(syms):
    return pd.DataFrame({"symbol": syms, "price": [10.0] * len(syms),
                         "market_cap": [1e10] * len(syms)})


def test_holdings_forced_into_universe(store):
    """000001（主板）不在 boards 过滤池，但持仓 → 强制并入。"""
    store.execute("INSERT INTO paper_position(symbol, qty, avg_cost, last_price) "
                  "VALUES('000001', 100, 10.0, 10.0)")
    ctx = _ctx(store, _snap(["300001", "688001", "000001"]))
    UniverseStage().run(ctx)
    assert "000001" in ctx.universe
    assert "300001" in ctx.universe


def test_non_holding_filtered_out_normally(store):
    """非持仓仍按过滤池走（000001 不持仓 → 不入池）。"""
    ctx = _ctx(store, _snap(["300001", "688001", "000001"]))
    UniverseStage().run(ctx)
    assert "000001" not in ctx.universe
