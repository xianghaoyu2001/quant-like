"""2026-10-27 审计 t3 §6.1：回放两遍迭代不收敛的可观测判据。

旧实现固定跑 passes 遍且不检查收敛：pass2 用 pass1 的持仓做"已持仓不加仓"降级，
但 pass2 的引擎从空仓起跑 → 被降级的买入永远买不到 → 持仓/仓位系统性偏低
（生产实测全年平均 1.5 只、最多 2 只、仓位 18.6%）。新增 _holdings_diff_ratio
+ 未收敛 WARNING + metrics 里 replay_converged/replay_last_pass_diff。
"""

from __future__ import annotations

from aiq.pipeline.replay import _holdings_diff_ratio


def test_diff_ratio_identical_is_zero():
    a = {"2026-01-05": {"600000", "600001"}, "2026-01-06": {"600000"}}
    assert _holdings_diff_ratio(a, a) == 0.0


def test_diff_ratio_disjoint_is_one():
    a = {"2026-01-05": {"600000"}}
    b = {"2026-01-05": {"600001"}}
    assert _holdings_diff_ratio(a, b) == 1.0


def test_diff_ratio_partial():
    a = {"2026-01-05": {"600000", "600001"}}
    b = {"2026-01-05": {"600000"}}
    # union=2，不同元素 1（600001）→ 0.5
    assert abs(_holdings_diff_ratio(a, b) - 0.5) < 1e-9


def test_diff_ratio_none_inputs():
    assert _holdings_diff_ratio(None, {"2026-01-05": {"600000"}}) == 1.0
    assert _holdings_diff_ratio(None, None) == 1.0


def test_diff_ratio_handles_missing_dates():
    a = {"2026-01-05": {"600000"}}
    b = {"2026-01-05": {"600000"}, "2026-01-06": {"600001"}}
    # 2026-01-06: a 空集、b 一只 → 差异 1.0；两天平均 0.5
    assert abs(_holdings_diff_ratio(a, b) - 0.5) < 1e-9
