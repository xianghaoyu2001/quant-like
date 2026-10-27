# -*- coding: utf-8 -*-
"""S2 收敛回归测试（2026-10-27）：统一评估入口 + 旧脚本薄兼容层。

只锁"结构契约"（名称/入口/成本口径），不重新验证已被 test_eval_* 覆盖的数值口径；
保证：① scripts/eval_model.py、scripts/eval_portfolio.py 可导入且入口存在；
      ② 旧脚本 eval_windows/eval_ab 的 re-export 名字不断链（importlib 按路径加载）；
      ③ 成本口径单一来源（cfg.backtest → 0.0030）。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (str(ROOT), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_eval_model_entry_exists():
    import eval_model

    assert callable(eval_model.main)
    assert set(eval_model._SUBCOMMANDS) == {"single", "windows"}
    assert callable(eval_model.eval_single_main)
    assert callable(eval_model.eval_windows_main)


def test_eval_portfolio_entry_exists():
    import eval_portfolio

    assert callable(eval_portfolio.main)
    assert callable(eval_portfolio.long_net_portfolio)


def test_cost_single_source():
    import eval_model

    cfg = {"backtest": {"commission_rate": 0.00025, "stamp_tax_rate": 0.0005,
                        "slippage": 0.001}}
    assert eval_model.cost_rate_from_cfg(cfg) == pytest.approx(0.0030, abs=1e-12)
    # 旧脚本与统一入口必须给出同一个成本值（单一来源）
    ew = _load_by_path("_t_s2_windows", SCRIPTS / "eval_windows.py")
    assert ew.cost_rate_from_cfg(cfg) == eval_model.cost_rate_from_cfg(cfg)


def test_legacy_windows_reexports():
    ew = _load_by_path("_t_s2_windows2", SCRIPTS / "eval_windows.py")
    for name in ("cost_rate_from_cfg", "_daily_alpha", "_paired", "main"):
        assert callable(getattr(ew, name)), name


def test_legacy_ab_reexports_shared_impl():
    import eval_model
    import eval_portfolio

    ea = _load_by_path("_t_s2_ab", SCRIPTS / "eval_ab.py")
    for name in ("apply_tradability_filter", "long_net_portfolio", "cost_rate_from_cfg"):
        assert callable(getattr(ea, name)), name
    # 必须与统一入口是同一个函数对象（不是复制实现）
    assert ea.apply_tradability_filter is eval_model.apply_tradability_filter
    assert ea.long_net_portfolio is eval_portfolio.long_net_portfolio


def test_eval_single_model_reexport():
    es = _load_by_path("_t_s2_single", SCRIPTS / "eval_single_model.py")
    for name in ("main", "_hac_se"):
        assert callable(getattr(es, name)), name
