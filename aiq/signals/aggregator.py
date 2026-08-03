"""信号聚合：ML 分 × 新闻情绪 × 多智能体裁定 → 最终评分与操作建议。"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

ACTION_SCORE = {"buy": 1.0, "hold": 0.0, "sell": -1.0}


def rank_normalize(scores: dict[str, float]) -> dict[str, float]:
    """按分位把评分归一化到 [0,1]。

    全等分（退化模型输出近乎常数）时返回 0.5：否则 argsort().argsort() 会给
    相等的值伪造任意排序，导致池内排名错乱、LLM 分析池取到乱序标的（audit MEDIUM）。
    """
    if not scores:
        return {}
    arr = np.array(list(scores.values()))
    if np.std(arr) < 1e-12 or len(np.unique(arr)) <= 1:
        return {k: 0.5 for k in scores}
    order = arr.argsort().argsort()
    norm = order / max(len(arr) - 1, 1)
    return {k: float(n) for k, n in zip(scores.keys(), norm)}


def combine(ml_scores: dict[str, float],
            news_scores: dict[str, float] | None = None,
            agent_verdicts: dict[str, dict] | None = None,
            w_ml: float = 0.5, w_news: float = 0.3, w_agent: float = 0.2,
            buy_threshold: float = 0.65, sell_threshold: float = 0.35,
            top_k_recommend: int = 5, min_recommend_score: float = 0.35,
            holdings: set[str] | None = None,
            board_map: dict[str, str] | None = None,
            dynamic_buy_threshold: float | None = None,
            require_llm_for_candidate: bool = True,
            min_raw_score: float = 0.15) -> list[dict]:
    # min_raw_score：候选买入的模型原始分绝对下限——归一化分位随全市场
    # 分布漂移（早盘/午盘整体分变化），绝对分稳定，防"模型分没变但排名剧变"的假信号
    """返回按 final_score 降序的推荐列表：
    [{symbol, ml_score, news_score, agent_action, final_score, action, confidence, reasons}]

    top_k_recommend：把评分最高的前 K 名（final_score >= min_recommend_score）标为
    "buy 候选"——弱模型/无新闻源场景下的务实输出（相对排名，置信度如实反映强度）。
    dynamic_buy_threshold：当日 final_score 分位阈值（P1-7 动态阈值）：高于该值
    且 >= min_recommend_score 的股票即使低于绝对 buy_threshold 也可进入候选买入。
    require_llm_for_candidate=True（默认）：候选兜底买入要求该股有 LLM 信息
    （agent 裁定或新闻情绪）——否则纯 ML 高分但未经 LLM 复核的股票不会被兜底买入
    （用户纪律：买入必须有 LLM 辩论/新闻记录；防"池外股票被兜底买入"错位）。
    board_map: {symbol: 板块} 时 ML 分按板块分别归一化；None 时全市场归一化。
    """
    if board_map:
        by_board: dict[str, dict[str, float]] = {}
        for sym, s in ml_scores.items():
            by_board.setdefault(board_map.get(sym, "other"), {})[sym] = s
        ml_norm = {}
        for sub in by_board.values():
            ml_norm.update(rank_normalize(sub))
    else:
        ml_norm = rank_normalize(ml_scores)
    news_scores = news_scores or {}
    agent_verdicts = agent_verdicts or {}

    out = []
    for symbol, ml in ml_norm.items():
        news = news_scores.get(symbol)
        verdict = agent_verdicts.get(symbol)
        final = w_ml * ml
        reasons = []
        news_negative = news is not None and news <= -0.15
        if news is not None:
            # 正负都计入：利好加分、利空减分（利空可直接压低到卖出区）
            final += w_news * news
            if news > 0.15:
                reasons.append(f"新闻偏利好({news:.2f})")
            elif news_negative:
                reasons.append(f"新闻偏利空({news:.2f})")
        agent_sig = 0.0
        if verdict:
            # P1-7 连续信号：动作×确信度全额计入（含负值），不再 max(0,·) 截断——
            # 智能体卖出/负面裁定应压分，观望保持中性。
            agent_sig = ACTION_SCORE.get(verdict["action"], 0.0) * verdict["conviction"]
            final += w_agent * agent_sig
            if verdict["action"] == "sell":
                final -= w_agent * 0.3  # 强卖出信号额外压制
            if verdict.get("reasoning"):
                reasons.append(verdict["reasoning"][:60])
        if ml > 0.75:
            reasons.append(f"ML分{ml:.2f}")

        if final >= buy_threshold:
            action = "buy"
        elif final <= sell_threshold and (
                (verdict and verdict["action"] == "sell")
                or (holdings and symbol in holdings and news_negative)):
            # 卖出：LLM 裁定卖出；或持仓股遭遇强利空新闻（负面情绪驱动卖出）
            action = "sell"
        else:
            action = "hold"
        confidence = min(1.0, abs(final - 0.5) * 2)
        out.append({
            "symbol": symbol, "ml_score": ml, "raw_score": ml_scores.get(symbol),
            "news_score": news,
            "agent_action": verdict["action"] if verdict else None,
            "final_score": final, "action": action, "confidence": confidence,
            "reasons": reasons, "is_candidate": False,
        })
    ranked = sorted(out, key=lambda x: x["final_score"], reverse=True)
    # 动态分位阈值：高于当日分位值的股票也进入候选（P1-7）
    dyn_floor = min_recommend_score
    if dynamic_buy_threshold is not None:
        dyn_floor = max(min_recommend_score, dynamic_buy_threshold)
    # 相对排名推荐：前 K 名作为买入候选（绝不覆盖明确卖出/LLM 明确观望/LLM 明确卖出）。
    for i, r in enumerate(ranked):
        if r.get("agent_action") == "sell":
            continue  # LLM 裁定卖出，绝不兜底改 buy（修复 codex 审查 P1-1）
        above_dyn = dynamic_buy_threshold is not None and r["final_score"] >= dyn_floor
        if (i < top_k_recommend or above_dyn) and r["final_score"] >= min_recommend_score and r["action"] != "sell":
            # 用户纪律：候选兜底买入必须有 LLM 复核（裁定或新闻情绪），
            # 防"池外股票被兜底买入"（LLM 池与最终候选位排序错位问题）
            if require_llm_for_candidate and not (r.get("agent_action") or r.get("news_score") is not None):
                r["reasons"].append("无 LLM 复核，候选买入被隔离约束拦截")
                r["is_candidate"] = False
                continue
            # 绝对分门槛：原始分低于下限不候选（归一化分位随市场分布漂移，绝对分稳定）
            if (r.get("raw_score") is not None and r["raw_score"] < min_raw_score
                    and not (r.get("agent_action") or r.get("news_score") is not None)):
                r["reasons"].append(f"原始分 {r['raw_score']:.3f} 低于绝对门槛 {min_raw_score}，候选拦截")
                r["is_candidate"] = False
                continue
            if require_llm_for_candidate and not (r.get("agent_action") or r.get("news_score") is not None):
                r["reasons"].append("无 LLM 复核，候选买入被隔离约束拦截")
                r["is_candidate"] = False
                continue
            if (verdict := r.get("agent_action")) and verdict == "hold":
                if r["action"] != "hold":
                    r["action"] = "hold"
                    r["reasons"].append("LLM 裁定观望，不强制买入")
                continue
            if r["action"] != "buy":
                # 仅"hold 被兜底改 buy"才标候选；阈值触发的 buy 保持真实标签
                r["reasons"].append("相对排名靠前(候选)" if not above_dyn else "动态分位候选")
                r["is_candidate"] = True
            r["action"] = "buy"
            r["confidence"] = max(r["confidence"], 0.4)
    return ranked
