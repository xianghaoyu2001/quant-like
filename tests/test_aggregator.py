"""信号聚合边界测试（P3-6）：退化模型兜底、全 hold 不标买、sell 不标候选。"""

from __future__ import annotations

from aiq.signals.aggregator import combine, rank_normalize


def test_rank_normalize_degenerate():
    """全等分（退化模型）→ 统一 0.5，不伪造排序。"""
    assert rank_normalize({"a": 1.0, "b": 1.0}) == {"a": 0.5, "b": 0.5}
    assert rank_normalize({}) == {}


def test_combine_no_buy_when_all_hold():
    """LLM 全 hold 时高分股不标买入（避免"LLM 观望但信号标买"矛盾）。"""
    recs = combine({"a": 0.9, "b": 0.8},
                   agent_verdicts={"a": {"action": "hold", "conviction": 0.9,
                                         "reasoning": "观望"},
                                   "b": {"action": "hold", "conviction": 0.9,
                                         "reasoning": "观望"}},
                   top_k_recommend=5)
    actions = {r["symbol"]: r["action"] for r in recs}
    assert actions["a"] == "hold"
    assert actions["b"] == "hold"


def test_combine_sell_never_marked_candidate():
    """LLM 明确卖出的高分股保持 sell，绝不标为买入候选。"""
    recs = combine({"a": 0.9},
                   agent_verdicts={"a": {"action": "sell", "conviction": 0.95,
                                         "reasoning": "重大利空"}},
                   top_k_recommend=5)
    r = recs[0]
    assert r["action"] == "sell"
    assert r["is_candidate"] is False


def test_combine_llm_sell_not_overridden_to_buy():
    """LLM 裁定卖出时，即使 ML 分极高也不被兜底改 buy（codex 审查 P1-1）。"""
    recs = combine({"a": 0.99}, news_scores={"a": 0.2},
                   agent_verdicts={"a": {"action": "sell", "conviction": 0.95,
                                         "reasoning": "利空"}},
                   top_k_recommend=5)
    r = recs[0]
    assert r["action"] != "buy"
    assert r["is_candidate"] is False


def test_combine_top_k_candidates():
    """相对排名兜底：高分且无 LLM 否决 → 标候选 buy（需 LLM 信息，用户纪律）。"""
    recs = combine({"a": 0.5, "b": 0.49, "c": 0.48}, top_k_recommend=2,
                   require_llm_for_candidate=False)  # 纯 ML 场景显式关闭隔离约束
    by = {r["symbol"]: r for r in recs}
    assert by["a"]["action"] == "buy"
    assert by["a"]["is_candidate"] is True
    assert by["c"]["action"] == "hold"


def test_combine_candidate_requires_llm():
    """默认纪律：无 LLM 信息（无裁定/无新闻）的纯 ML 高分股不被兜底买入。"""
    recs = combine({"a": 0.5, "b": 0.49}, top_k_recommend=2)
    by = {r["symbol"]: r for r in recs}
    assert by["a"]["action"] == "hold"
    assert by["a"]["is_candidate"] is False
    assert "无 LLM 复核" in by["a"]["reasons"][-1]
    # 有新闻情绪的股票可以兜底买入
    recs2 = combine({"a": 0.5, "b": 0.49}, news_scores={"a": 0.1}, top_k_recommend=2)
    by2 = {r["symbol"]: r for r in recs2}
    assert by2["a"]["action"] == "buy"


def test_combine_board_normalized():
    """board_map 时 ML 分按板块分别归一化（与训练 date+board 分组一致，Codex P1）。"""
    scores = {"688001": 0.9, "688002": 0.1, "600001": 0.9, "600002": 0.1}
    board = {"688001": "688", "688002": "688", "600001": "main", "600002": "main"}
    recs = combine(scores, board_map=board, top_k_recommend=2)
    by = {r["symbol"]: r for r in recs}
    # 两板块各自头名的 ml_score 都 = 1.0（板块内归一化），不再被另一板块挤压
    assert by["688001"]["ml_score"] == 1.0
    assert by["600001"]["ml_score"] == 1.0
    assert by["688002"]["ml_score"] == 0.0
