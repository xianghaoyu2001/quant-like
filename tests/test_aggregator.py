"""信号聚合测试（扩展版语义）：final = ML 池内分位（唯一决策量），
news/agent 只进 reasons，combine 不再产出 sell、无绝对阈值。"""

from __future__ import annotations

import pytest

from aiq.signals.aggregator import _normalize_pool, combine, rank_normalize


def test_rank_normalize_degenerate():
    """全等分（退化模型）→ 统一 0.5，不伪造排序。"""
    assert rank_normalize({"a": 1.0, "b": 1.0}) == {"a": 0.5, "b": 0.5}
    assert rank_normalize({}) == {}


def test_normalize_pool_top_k_in_pool_others_neutral():
    """池内分位：仅 top-K 进池，池外统一 0.5（不参与排名）。"""
    scores = {"a": 0.9, "b": 0.8, "c": 0.1, "d": 0.05}
    out = _normalize_pool(scores, top_k=2)
    assert out["a"] == 1.0          # 池内最高
    assert out["b"] == 0.5          # 池内次高（average-rank 2/4 只）
    assert out["c"] == 0.5          # 池外中性
    assert out["d"] == 0.5


def test_normalize_pool_holdings_stay_in_pool():
    """持仓股无论分多低都留在池内参与排名（输出不丢）。"""
    scores = {"a": 0.9, "b": 0.8, "c": 0.1, "d": 0.001}
    out = _normalize_pool(scores, holdings={"d"}, top_k=2)
    assert out["d"] == pytest.approx(1 / 3)   # 池 = top2+持仓 3 只，d 排末位 1/3
    assert out["c"] == 0.5          # 非持仓非 top → 中性


def test_normalize_pool_board_map():
    """board_map 时按板块分池归一化（与训练 date+board 分组一致）。"""
    scores = {"688001": 0.9, "688002": 0.1, "600001": 0.9, "600002": 0.1}
    board = {"688001": "688", "688002": "688", "600001": "main", "600002": "main"}
    out = _normalize_pool(scores, top_k=2, board_map=board)
    # 两板块各自头名 = 1.0（板块内归一化，不再被另一板块挤压）
    assert out["688001"] == 1.0
    assert out["600001"] == 1.0
    assert out["688002"] == 0.5
    assert out["600002"] == 0.5


def test_combine_top_k_are_buy():
    """ML 排名前 K → buy + 候选标注（唯一决策量，无绝对阈值）。"""
    recs = combine({"a": 0.9, "b": 0.8, "c": 0.1}, top_k_recommend=2)
    by = {r["symbol"]: r for r in recs}
    assert by["a"]["action"] == "buy"
    assert by["a"]["is_candidate"] is True
    assert by["b"]["action"] == "buy"
    assert by["c"]["action"] == "hold"
    assert by["c"]["is_candidate"] is False


def test_combine_never_emits_sell():
    """combine 不再产出 sell（卖出仅由风控硬规则在 stages 层触发）。"""
    recs = combine({"a": 0.9, "b": 0.1},
                   agent_verdicts={"a": {"action": "sell", "conviction": 0.95,
                                         "reasoning": "重大利空"}},
                   news_scores={"a": -0.9},
                   top_k_recommend=5)
    assert all(r["action"] != "sell" for r in recs)


def test_combine_news_agent_only_reasons():
    """news/agent 不进 final_score：只保留为 reasons 信息字段。"""
    recs = combine({"a": 0.9, "b": 0.1},
                   news_scores={"a": -0.9},
                   agent_verdicts={"a": {"action": "sell", "conviction": 0.95,
                                         "reasoning": "利空"}},
                   top_k_recommend=5)
    r = next(x for x in recs if x["symbol"] == "a")
    assert r["final_score"] == pytest.approx(1.0)   # 池内分位 1.0，未被新闻/裁定拖低
    assert r["news_score"] == pytest.approx(-0.9)
    assert r["agent_action"] == "sell"
    assert any(x.startswith("新闻(-0.90)") for x in r["reasons"])
    assert any("裁定:sell/0.9" in x for x in r["reasons"])


def test_combine_pure_ml_candidate_no_llm_required():
    """纯 ML（无 LLM 信息）高分股直接候选买入（LLM/ML 结构隔离，无复核门）。"""
    recs = combine({"a": 0.5, "b": 0.49}, top_k_recommend=2)
    by = {r["symbol"]: r for r in recs}
    assert by["a"]["action"] == "buy"
    assert by["a"]["is_candidate"] is True


def test_combine_holdings_always_in_output():
    """持仓股无论原始分多低都保留在 combine 输出。"""
    scores = {f"60{i:04d}": float(i) / 1000 for i in range(1, 300)}
    scores["600001"] = 0.001
    recs = combine(scores, holdings={"600001"}, top_k_recommend=5)
    by = {r["symbol"]: r for r in recs}
    assert "600001" in by
    assert by["600001"]["action"] == "hold"     # 低分持仓不被标买
    assert by["600001"]["is_candidate"] is False


def test_combine_board_normalized():
    """board_map 时 ML 分按板块分别归一化（与训练 date+board 分组一致）。"""
    scores = {"688001": 0.9, "688002": 0.1, "600001": 0.9, "600002": 0.1}
    board = {"688001": "688", "688002": "688", "600001": "main", "600002": "main"}
    recs = combine(scores, board_map=board, top_k_recommend=2)
    by = {r["symbol"]: r for r in recs}
    # 两板块各自头名的 ml_score 都 = 1.0（板块内归一化），不被另一板块挤压
    assert by["688001"]["ml_score"] == 1.0
    assert by["600001"]["ml_score"] == 1.0
    assert by["688002"]["ml_score"] == 0.5
