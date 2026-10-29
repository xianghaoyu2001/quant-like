# -*- coding: utf-8 -*-
"""tests/test_preflight_audit_fixes.py —— 审计修复验收器的 pytest 入口。

分工（与 Lead 约定一致）：
- 本文件覆盖**配置层**断言（"至少配置断言部分"）：12 个生效配置值 + 4 个死键
  （repo / 便携 live / server 三份 YAML）。
- 代码层是静态检查（AST/源码文本），由 scripts/preflight_audit_fixes.py 单独运行；
  这里只做结构冒烟（检查器能跑完、结构合法），避免其他人正在改 eval 脚本期间误红。

状态语义：PENDING=修复尚未落地 → pytest.skip（不算失败）；已落地但取值错误 → FAIL。
"""
from __future__ import annotations

import json

import pytest

from scripts.preflight_audit_fixes import (CONFIG_EXPECT, DEAD_KEYS, FAIL, PASS,
                                           PENDING, code_checks, config_value_checks,
                                           dead_key_checks, exit_code, summarize)

CONFIG_KEYS = [key for key, _pred, _exp in CONFIG_EXPECT]


def _by_id(rows):
    return {r["id"]: r for r in rows}


# ---------------------------------------------------------------- 配置层断言 ----
@pytest.mark.parametrize("key", CONFIG_KEYS)
def test_config_value_fix(key):
    """load_config() 的生效值必须满足本轮修复期望（PENDING=修复未落地→skip）。"""
    row = _by_id(config_value_checks()).get("config/%s" % key)
    assert row is not None, "验收器未产出 config/%s 检查项" % key
    if row["status"] == PENDING:
        pytest.skip("修复尚未落地：%s 期望 %s，实际 %s"
                    % (key, row["expected"], row["actual"]))
    assert row["status"] == PASS, (
        "配置断言失败：%s 期望 %s，实际 %s；%s"
        % (key, row["expected"], row["actual"], row["detail"]))


@pytest.mark.parametrize("key", DEAD_KEYS)
def test_dead_key_removed(key):
    """死键必须已从三份 YAML（repo/live/server）消失。"""
    row = _by_id(dead_key_checks()).get("config/dead_key/%s" % key)
    assert row is not None, "验收器未产出 config/dead_key/%s 检查项" % key
    if row["status"] == PENDING:
        pytest.skip("死键尚未清理：%s" % row["actual"])
    assert row["status"] == PASS, (
        "死键未清理：%s 期望 %s，实际 %s；%s"
        % (key, row["expected"], row["actual"], row["detail"]))


# ------------------------------------------------------------ 验收器自身质量 ----
def test_load_config_check_present():
    """验收器至少有一条 load_config() 冒烟项（配置可加载是其余断言的前提）。"""
    row = _by_id(config_value_checks()).get("config/load_config")
    assert row is not None
    assert row["status"] in (PASS, FAIL)
    assert row["status"] == PASS, "load_config() 不可用：%s" % row["actual"]


def test_results_shape_and_unique_ids():
    rows = config_value_checks() + dead_key_checks()
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "检查项 id 重复"
    assert {r["status"] for r in rows} <= {PASS, PENDING, FAIL}
    for r in rows:
        assert set(("id", "layer", "title", "expected", "actual",
                    "status", "detail")) <= set(r)
        assert isinstance(r["expected"], str) and isinstance(r["actual"], str)
        assert r["layer"] == "config"


def test_config_predicates_semantics():
    """断言谓词本身方向正确（防止"门装反了"把 0.02 也判 PASS）。"""
    preds = {k: p for k, p, _e in CONFIG_EXPECT}
    assert preds["ml.min_ic"](0.05) and preds["ml.min_ic"](0.08)
    assert not preds["ml.min_ic"](0.02)
    assert not preds["ml.min_ic"]("0.05")          # 类型错误也是失败
    assert preds["ml.min_test_days"](60) and not preds["ml.min_test_days"](0)
    assert preds["ml.min_critical_coverage"](0.5)
    assert not preds["ml.min_critical_coverage"](0.3)
    # E1 实验（部署文件并入最近 ~10 个月）不显著更好：Top5 Δalpha −0.465%/t=−1.29、
    # Top10 +0.532%/t=+1.19 → 期望 False（Lead 2026-10-27 更正）。
    assert preds["ml.deploy_refit_all"](False)
    assert not preds["ml.deploy_refit_all"](True)
    assert preds["ml.label_board_neutral"](False)
    assert not preds["ml.label_board_neutral"](True)
    # 2026-10-29 低本金落地配置：k=4 / 单只 25% / max_frac≤35% / 最多 4 只（用户决定）。
    assert preds["signals.top_k_recommend"](4)
    assert not preds["signals.top_k_recommend"](10)
    assert preds["profiles.main.signals.position_frac"](0.25)
    assert not preds["profiles.main.signals.position_frac"](0.12)
    assert preds["profiles.main.signals.max_frac"](0.30)
    assert preds["profiles.main.signals.max_frac"](0.25)
    assert not preds["profiles.main.signals.max_frac"](0.40)
    assert preds["profiles.main.risk_rules.max_positions"](4)
    assert not preds["profiles.main.risk_rules.max_positions"](8)
    assert preds["backtest.cap_new_opens"](False)
    assert not preds["backtest.cap_new_opens"](True)
    assert preds["backtest.live_universe_parity"](True)
    assert not preds["backtest.live_universe_parity"](False)
    assert preds["data.qfq_backfill_days"](90)
    assert not preds["data.qfq_backfill_days"](0)


def test_exit_code_semantics():
    assert exit_code([{"status": PASS}]) == 0
    assert exit_code([{"status": PENDING}]) == 0
    assert exit_code([{"status": PENDING}], strict=True) == 1
    assert exit_code([{"status": FAIL}]) == 1


def test_summarize_counts():
    rows = [{"status": PASS}, {"status": PENDING}, {"status": FAIL}]
    assert summarize(rows) == {PASS: 1, PENDING: 1, FAIL: 1}


def test_code_checks_structural_smoke():
    """代码层检查器必须都能跑完并给出合法结构（不强制 PASS，避免半成品误红）。"""
    rows = code_checks()
    assert rows, "代码层检查项为空"
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids))
    for r in rows:
        assert r["status"] in (PASS, PENDING, FAIL), r


def test_preflight_main_json(tmp_path):
    """跑一次 --layer config --json：JSON 可解析、FAIL=0（配置回归时红）。"""
    from scripts.preflight_audit_fixes import main
    out = tmp_path / "preflight.json"
    rc = main(["--layer", "config", "--json", str(out), "--quiet"])
    assert out.exists(), "preflight 未写出 JSON"
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["summary"].get(FAIL, 0) == 0, (
        "配置层有 FAIL：%s"
        % [c["id"] for c in data["checks"] if c["status"] == FAIL])
    assert len(data["checks"]) >= len(CONFIG_EXPECT) + len(DEAD_KEYS)
    assert rc == 0
