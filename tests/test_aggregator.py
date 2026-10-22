"""信号聚合测试（扩展版语义）：final = ML 池内分位（唯一决策量），
news/agent 只进 reasons，combine 不再产出 sell、无绝对阈值。"""

from __future__ import annotations

import pytest

from aiq.signals.aggregator import _normalize_pool, combine, rank_normalize


def test_rank_normalize_degenerate():
    """全等分（退化模型）→ 统一 0.5，不伪造排序。"""
    assert rank_normalize({"a": 1.0, "b": 1.0}) == {"a": 0.5, "b": 0.5}
    assert rank_normalize({}) == {}


def test_normalize_pool_top_k_in_pool_others_floor():
    """池内分位：仅 top-K 进池；池外必须**严格低于**池内任何名次。

    P（2026-10-22 P2-7 池外倒挂）：旧实现池外给中性 0.5，而池内末位只有
    0.5/N < 0.5 → combine 按 final_score 降序取 top_k 时会把池外随机股
    排进去，真正的第 1、2 名反而落选（0 持仓时 pool=top_k=5 必现）。
    现改为池外 0.0，并在此锁定"取 top_k 恰好等于原始分最高的 K 只"。
    """
    scores = {"a": 0.9, "b": 0.8, "c": 0.1, "d": 0.05}
    out = _normalize_pool(scores, top_k=2)
    assert out["a"] == 1.0          # 池内最高
    assert out["b"] == 0.5          # 池内次高（average-rank 2/2）
    assert out["c"] == 0.0          # 池外：必须低于池内任何名次
    assert out["d"] == 0.0

    # 核心不变量：按归一化分取 top_k，必须还原原始分最高的 K 只
    topk = sorted(out, key=lambda s: out[s], reverse=True)[:2]
    assert set(topk) == {"a", "b"}, f"top_k 取到池外股：{topk}"


def test_normalize_pool_holdings_stay_in_pool():
    """持仓股无论分多低都留在池内参与排名（输出不丢）。"""
    scores = {"a": 0.9, "b": 0.8, "c": 0.1, "d": 0.001}
    out = _normalize_pool(scores, holdings={"d"}, top_k=2)
    assert out["d"] == pytest.approx(1 / 3)   # 池 = top2+持仓 3 只，d 排末位 1/3
    assert out["c"] == 0.0          # 非持仓非 top → 池外下限（旧值 0.5 会倒挂）


def test_normalize_pool_board_map():
    """board_map 是**回滚开关**（legacy opt-in）：显式传入才按板块分池归一化。

    P0-5（2026-10-22 审计 D）：该语义默认已关闭（决策链不再传 board_map）——
    每池第 1 名恒 1.0 会强制每板块各占一席，且归一化分母随该板块持仓数漂移
    （正反馈）。此处只锁定"开关仍可用"，不代表默认口径。
    """
    scores = {"688001": 0.9, "688002": 0.1, "600001": 0.9, "600002": 0.1}
    board = {"688001": "688", "688002": "688", "600001": "main", "600002": "main"}
    out = _normalize_pool(scores, top_k=2, board_map=board)
    # 两板块各自头名 = 1.0（板块内归一化）——legacy 开关行为，仅回滚时使用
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


def test_combine_single_pool_ranks_by_raw_score():
    """P0-5 回归：默认（不传 board_map）= 全市场单池 → 按 raw 分排名。

    旧默认 board_pool_normalize=True 时，每个板块第 1 名的归一化分恒 1.0，
    低分板块的头名会挤掉高分板块的第 2 名（生产实证：主板第 2 名 raw 0.99867
    落选 / 科创板第 2 名 raw 0.98617 入选）。单池下按 raw 取前 2。
    """
    scores = {"600001": 0.99, "600002": 0.98,        # 主板第 1/2 名（raw 高）
              "688001": 0.30, "688002": 0.20}        # 科创板第 1/2 名（raw 低）
    board = {"600001": "main", "600002": "main",
             "688001": "688", "688002": "688"}
    recs = combine(scores, top_k_recommend=2)
    assert {r["symbol"] for r in recs if r["action"] == "buy"} == {"600001", "600002"}
    # legacy 分池开关（显式 board_map）：科创板第 1 名靠池内恒 1.0 挤掉主板第 2 名
    recs_bm = combine(scores, board_map=board, top_k_recommend=2)
    assert {r["symbol"] for r in recs_bm if r["action"] == "buy"} == {"600001", "688001"}


# ---------------- 决策链默认值（P0-5 / P0-6） ----------------

def _chain(sig: dict, ml_scores: dict):
    from aiq.signals.decision import build_decision_chain
    cfg = {"signals": dict(sig), "risk_rules": {}}
    recs, _regime = build_decision_chain(
        cfg, ml_scores, features=None, news_scores=None, agent_verdicts=None,
        holdings=set(), store=None, now=None, cycle_id="t",
        persist_regime=False)
    return {r["symbol"] for r in recs if r["action"] == "buy"}


def test_decision_chain_board_pool_normalize_off_by_default():
    """P0-5 回归：signals 未显式配置时 board_pool_normalize 默认 False。

    若默认仍为 True，两个板块的头名会被强制各占一席（raw 0.30 的科创板股
    挤掉 raw 0.98 的主板第 2 名）；默认关闭后按 raw 取前 2。
    """
    ml = {"600001": 0.99, "600002": 0.98, "688001": 0.30, "688002": 0.20}
    assert _chain({"top_k_recommend": 2}, ml) == {"600001", "600002"}
    # 显式打开开关（回滚路径）→ 恢复分板块强制代表
    assert _chain({"top_k_recommend": 2, "board_pool_normalize": True},
                  ml) == {"600001", "688001"}


def test_decision_chain_max_star_frac_off_by_default():
    """P0-6 回归：max_star_frac 默认 0（关闭），科创板候选不再按只数比例砍。

    旧默认 0.3：3 只看多信号里 3 只全是科创板 → 只留 ceil(3*0.3)=1 只。
    该参数语义是"候选只数占比"而非"持仓市值占比"，双轨后应由 sleeve 资金
    上限表达，故默认关闭；显式配置时逻辑仍生效（兼容/回滚）。
    """
    ml = {"688001": 0.99, "688002": 0.98, "688003": 0.97}
    assert _chain({"top_k_recommend": 3}, ml) == {"688001", "688002", "688003"}
    assert _chain({"top_k_recommend": 3, "max_star_frac": 0.3},
                  ml) == {"688001"}
