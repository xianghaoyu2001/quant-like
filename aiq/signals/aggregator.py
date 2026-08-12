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
    # P（2026-08-12 ReviewPredictPath P2）：去 NaN + 常数守卫——NaN 键在
    # sorted 比较恒 False（占池名额挤掉真实高分）、常数输入退化为插入序任意
    # 选股（旧退化模型在回测中每天"任意买入"无告警）
    _clean = {s2: float(v2) for s2, v2 in scores.items()
              if v2 is not None and v2 == v2}
    if len(_clean) < 2:
        return {s2: 0.5 for s2 in scores}
    if np.std(list(_clean.values())) < 1e-12:
        return {s2: 0.5 for s2 in scores}
    scores = _clean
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
    # P（2026-08-12 ReviewPredictPath P2）：去 NaN + 常数守卫——NaN 键在
    # sorted 比较恒 False（占池名额挤掉真实高分）、常数输入退化为插入序任意
    # 选股（旧退化模型在回测中每天"任意买入"无告警）
    _clean = {s2: float(v2) for s2, v2 in scores.items()
              if v2 is not None and v2 == v2}
    if len(_clean) < 2:
        return {s2: 0.5 for s2 in scores}
    if np.std(list(_clean.values())) < 1e-12:
        return {s2: 0.5 for s2 in scores}
    scores = _clean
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
            buy_threshold: float = 0.65, sell_threshold: float = 0.35,
            top_k_recommend: int = 5, min_recommend_score: float = 0.35,
            holdings: set[str] | None = None,
            board_map: dict[str, str] | None = None,
            news_clamp: float = 0.3) -> list[dict]:
    """（2026-08-04 第一性原理重写 + 2026-08-12 参数清理）信号融合。

    否决制（明确）：final = ML 池内分位（唯一决策量）——news/agent 只进
    reasons 信息字段与过滤链否决，不参与加权。
    删除死参数：w_ml/w_news/w_agent（从未加权——加权制已否决）、
    dynamic_buy_threshold（从未使用）、require_llm_for_candidate/min_raw_score
    （仅签名出现）。买入 = ML 排名前 top_k_recommend；
    卖出 = 仅由风控硬规则在 stages 层触发。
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
