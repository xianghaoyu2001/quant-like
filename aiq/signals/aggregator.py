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
    # P（2026-10-22 P2-7 池外倒挂修复）：池内用平均秩 1..N 归一到 (0,1]，
    # 池外原先一律给中性 0.5 —— 但池内末位只有 0.5/N，小于 0.5，
    # 于是 combine 按 final_score 降序取 top_k 时会先把**池外 0.5 的随机股**
    # 和池内靠前的名次一起排进去，真正的第 1、2 名反而落选。
    # 复现：0 持仓时 pool=top_k=5，池内 =(0.1,0.3,0.5,0.7,0.9)，out=0.5
    # → top5 = 第5名(0.9)+第4名(0.7)+第3名(0.5)+2 只池外随机股。
    # 满仓 8 只时 pool=13，池内前 5 名都 >0.5，问题被掩盖——所以只在
    # 重置/新建账户的首个周期暴露，属于"一看就错但很难在生产现网发现"的坑。
    # 修法：池外给 0.0（严格低于池内任何名次），保持"池内>池外"的序关系。
    _floor = 0.0
    for s in scores:
        if s not in pool:
            out[s] = _floor
            continue
        below = int(np.sum(vals < scores[s]))
        eq = int(np.sum(vals == scores[s]))
        rank = below + (eq + 1) / 2.0          # pandas average-rank（升序）
        out[s] = rank / len(vals)
    return out


def combine(ml_scores: dict[str, float],
            news_scores: dict[str, float] | None = None,
            agent_verdicts: dict[str, dict] | None = None,
            top_k_recommend: int = 5,
            holdings: set[str] | None = None,
            board_map: dict[str, str] | None = None) -> list[dict]:
    """（2026-08-04 第一性原理重写 + 2026-08-13 死参数清理）信号融合。

    否决制（明确）：final = ML 池内分位（唯一决策量）——news/agent 只进
    reasons 信息字段与过滤链否决，不参与加权。
    P（2026-08-13 清理）：buy_threshold/sell_threshold/min_recommend_score/
    news_clamp 四个参数从未被函数体使用（否决制下无绝对阈值、无新闻加权）——
    此前 docstring 声称"已删"但签名仍保留，属屎山残留；现从签名彻底删除。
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
