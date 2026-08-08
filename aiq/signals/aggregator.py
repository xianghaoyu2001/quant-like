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


def _normalize_pool(scores: dict[str, float],
                    holdings: set[str] | None = None,
                    top_k: int = 5,
                    board_map: dict[str, str] | None = None) -> dict[str, float]:
    """池内分位归一化：仅 top-K + 持仓 池内 rank(pct)，池外给中性 0.5。

    8-3 事故修复：全市场归一化分随整体分布漂移（605566 归一化 0.998→0.006
    而原始分 0.2529 不变）；池内归一化让分数语义稳定。board_map 时按板块分池。
    """
    if not scores:
        return {}
    if board_map:
        out: dict[str, float] = {}
        for b in dict.fromkeys(board_map.values()):
            sub = {s: v for s, v in scores.items() if board_map.get(s) == b}
            out.update(_normalize_pool(sub, holdings, top_k, None))
        return out
    ranked = sorted(scores, key=lambda s: scores[s], reverse=True)
    pool = set(ranked[:top_k]) | (holdings or set())
    vals = np.array([scores[s] for s in ranked if s in pool], dtype=float)
    if len(vals) == 0:
        return {s: 0.5 for s in scores}
    out = {}
    for s in scores:
        if s not in pool:
            out[s] = 0.5
            continue
        below = int(np.sum(vals < scores[s]))
        eq = int(np.sum(vals == scores[s]))
        rank = below + (eq + 1) / 2.0          # pandas average-rank（升序）
        out[s] = rank / len(vals)
    return out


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
            min_raw_score: float = 0.15,
            news_clamp: float = 0.3) -> list[dict]:
    """（2026-08-04 第一性原理重写）信号融合：final = ML 池内分位（唯一决策量）。

    删除旧实现的三处结构性错误（审计 SignalPipeline R1-R4）：
    ① news/agent 线性加权——news 已进 ML 特征表（同源三重计数），且 signal 表
       news 覆盖率仅 0.5%；agent 裁定与 ML 排名系统性负相关（sell 裁定组 raw 分
       最高 0.374）——加权两份负相关噪声 = 噪声；
    ② 绝对阈值（buy 0.65/sell 0.35）——量纲不可加（ml 分位 vs news/agent [-1,1]），
       final 上限 0.79 使阈值结构上难达；
    ③ 动态分位阈值 + LLM 复核门——模型退化时把噪声摊成 [0,1] 引发"买入潮"
       （07-31 事故：80 买），LLM 池=买入池耦合使任一层退化归零整条链。
    news/agent 仅保留为 reasons 信息字段（可解释性），不影响分数与动作。
    买入 = ML 排名前 top_k_recommend；卖出 = 仅由风控硬规则在 stages 层触发。
    """
    ml_norm = _normalize_pool(ml_scores, holdings, top_k_recommend, board_map)
    news_scores = news_scores or {}
    agent_verdicts = agent_verdicts or {}

    out = []
    for symbol, ml in ml_norm.items():
        news = news_scores.get(symbol)
        verdict = agent_verdicts.get(symbol)
        reasons: list[str] = []
        if news is not None:
            reasons.append(f"新闻({news:+.2f})")
        if verdict:
            _v = verdict["action"] if verdict.get("action") else "?"
            _c = verdict.get("conviction") or 0.0
            reasons.append(f"裁定:{_v}/{_c:.1f}"
                           + (f" {verdict['reasoning'][:40]}" if verdict.get("reasoning") else ""))
        out.append({
            "symbol": symbol, "ml_score": ml, "raw_score": ml_scores.get(symbol),
            "news_score": news,
            "agent_action": verdict["action"] if verdict else None,
            "final_score": ml, "action": "hold", "confidence": float(ml),
            "reasons": reasons, "is_candidate": False,
        })
    ranked = sorted(out, key=lambda x: x["final_score"], reverse=True)
    for i, r in enumerate(ranked):
        if i < top_k_recommend:
            r["action"] = "buy"
            r["is_candidate"] = True
            r["confidence"] = max(r["confidence"], 0.4)
            r["reasons"].append("ML 排名前 K")
    return ranked
