"""本地 5 角色多智能体辩论链（TradingAgents-CN 的结构对齐实现）。

角色：金融分析师 → 研究员 → 交易员 → 风控团队 → 组合经理。
全部走 DeepSeek；输入均为 as-of 数据。
"""

from __future__ import annotations

import logging
from typing import Any

from aiq.llm.deepseek_client import DeepSeekClient

logger = logging.getLogger(__name__)


def _fmt_ctx(ctx: dict) -> str:
    out = []
    if ctx.get("name"):
        out.append(f"股票：{ctx['symbol']} {ctx['name']}")
    bars = ctx.get("bars")
    if bars is not None and len(bars):
        last = bars.iloc[-1]
        out.append(f"最新收盘：{last.get('close')}（{last.get('trade_date')}）")
        # P：近 60 日涨跌应取最近 60 根（原 iloc[0] 是上市首日，长期持仓股的
        # "近 60 日" 实际是上市以来累计涨跌，误导智能体）
        base = bars.iloc[-60] if len(bars) >= 60 else bars.iloc[0]
        out.append(f"近60日涨跌：{(float(bars.iloc[-1]['close']) / float(base['close']) - 1) * 100:.1f}%")
    if ctx.get("fundamentals") is not None and len(ctx["fundamentals"]):
        f0 = ctx["fundamentals"].iloc[-1].to_dict()
        out.append(f"基本面(公告日{ctx['fundamentals'].iloc[-1].get('announce_date')})：{f0}")
    if ctx.get("news") is not None and len(ctx["news"]):
        ndf = ctx["news"].head(8)
        if "publish_time" in ndf.columns:
            # 每条新闻标注发布时间 + 相对时间（用户要求：智能体必须感知新闻新旧）
            from datetime import datetime as _dt
            try:
                _up_to = _dt.fromisoformat(str(ctx.get("_up_to", ""))) if ctx.get("_up_to") else None
            except ValueError:
                _up_to = None
            titles = []
            for r in ndf.itertuples():
                ts = str(r.publish_time)[:19]
                rel = ""
                if _up_to is not None:
                    try:
                        pt = _dt.fromisoformat(ts)
                        mins = int((_up_to - pt).total_seconds() // 60)
                        if mins < 0:
                            rel = "（未来时间戳，注意核验）"
                        elif mins < 60:
                            rel = f"（{max(mins, 0)} 分钟前）"
                        elif mins < 1440:
                            rel = f"（{mins // 60} 小时前）"
                        else:
                            rel = f"（{mins // 1440} 天前）"
                    except (ValueError, TypeError):
                        pass
                titles.append(f"{ts}{rel} {r.title}")
            out.append(f"近期新闻（按发布时间，共 {len(ndf)} 条，注意时间远近）：" + "；".join(titles))
        else:
            titles = "；".join(str(x) for x in ndf["title"])
            out.append(f"近期新闻：{titles}")
    # 刻意不把 ML 模型分放进上下文：LLM 应独立基于新闻/基本面/价格判断，
    # 不被模型分锚定（否则辩论只是模型得分的回声，失去独立复核价值）。
    if ctx.get("news_score") is not None:
        out.append(f"新闻情绪初评：{ctx['news_score']:.2f}（-1利空 ~ +1利好，可参考但请独立判断）")
    # P2-4.6 事件上下文（业绩预告/解禁/减持）
    ev = (ctx.get("extra") or {}).get("events") or {}
    ev_lines = []
    if ev.get("f_forecast_change_pct") is not None:
        ev_lines.append(f"业绩预告净利变动约 {ev['f_forecast_change_pct']:.0f}%")
    if ev.get("f_unlock_days_away") is not None:
        ev_lines.append(f"{int(ev['f_unlock_days_away'])} 天后有限售解禁")
    if ev.get("f_reduce_ratio"):
        ev_lines.append(f"近期股东减持约 {float(ev['f_reduce_ratio']):.1f}%")
    if ev_lines:
        out.append("事件提示：" + "；".join(ev_lines))
    return "\n".join(out)


_VERDICT_SCHEMA = """输出严格 JSON：
{"action": "buy"|"hold"|"sell", "conviction": <float 0到1>, "reasoning": "<中文理由>"}
只输出 JSON。"""


def run_local_chain(client: DeepSeekClient, ctx: dict) -> dict:
    """五角色链式辩论，返回 {action, conviction, reasoning}。"""
    context = _fmt_ctx(ctx)

    # 全部角色保持思考模式（thinkmode）——用户明确要求，保证分析质量
    analyst = client.chat(
        "你是资深A股金融分析师，擅长基本面与技术面结合。给出对这只股票的核心观点（1-3句）。",
        f"{context}\n请输出你的分析观点。", thinking_mode=True)
    researcher = client.chat(
        "你是严谨的研究员，负责核实事实。基于下方分析师观点与新闻信息，指出关键风险与事实要点（1-3句）。",
        f"{context}\n分析师观点：{analyst}\n请核实并补充。", thinking_mode=True)
    trader = client.chat(
        "你是A股交易员。独立判断（不依赖任何模型分数）：①公告/新闻无明显利空 且 ②基本面或行业逻辑有真实支撑 "
        "两者满足即可给买入（确信度按支撑强度 0.5~0.9）；中性但无明显利空可给观望；"
        "基本面恶化/重大利空/跌破关键支撑 → 卖出。不追高但也不要错杀有真实逻辑的机会。给出立场（1-2句）。",
        f"{context}\n分析师：{analyst}\n研究员：{researcher}\n请给出交易立场。", thinking_mode=True)
    risk = client.chat(
        "你是风控专员，评估波动、涨跌停距离、流动性风险，提示仓位上限（1-2句）。"
        "只有确实存在高风险时才提示减仓，不要无依据地否决买入。",
        f"{context}\n交易员立场：{trader}\n请评估风险。", thinking_mode=True)
    verdict = client.complete_json(
        f"你是投资组合经理，综合团队意见做最终决策。独立判断（不依赖任何模型分数）："
        f"买入标准（从严）：①公告/新闻无明显利空 且 ②基本面或行业逻辑有真实且明确的支撑 "
        f"两者齐备且证据充分才 buy，确信度按证据强弱给 0.55~0.9；"
        f"证据不足/基本面平淡/逻辑模糊 → hold；重大利空/风险才 sell。"
        f"宁可错过、避免平庸标的，只对真正有逻辑的标的出手。{_VERDICT_SCHEMA}",
        f"{context}\n分析师：{analyst}\n研究员：{researcher}\n交易员：{trader}\n风控：{risk}\n请给出最终决策。")

    # 确定性动作锚定（不再强制买）：强负面新闻 → sell；低确信卖出不覆盖；
    # LLM 裁定 buy 但确信过低 → 降为 hold。防"全买/全卖"漂移。
    # 保守度校准（2026-08-01）：buy 门槛 0.5→0.55，conv 下限 0.5→0.55，
    # 介于"全池观望"与"无差别买入"之间，只保留有证据的买入。
    action = str(verdict.get("action", "hold"))
    if action not in ("buy", "hold", "sell"):
        action = "hold"                       # 非法动作降级观望（P0-8）
    try:
        conv = float(verdict.get("conviction", 0.5))
    except (TypeError, ValueError):
        conv = 0.5                            # 非法确信度容错（P0-8）
    conv = min(1.0, max(0.0, conv))
    news = ctx.get("news_score")
    if news is not None and news <= -0.4:
        action = "sell"
    elif action == "sell" and conv < 0.9:
        action = "hold"
    elif action == "buy" and conv < 0.55:
        action = "hold"
    if action == "buy":
        conv = max(conv, 0.55)

    return {
        "action": action,
        "conviction": conv,
        "reasoning": verdict.get("reasoning", ""),
        "agent_notes": {"analyst": analyst, "researcher": researcher,
                        "trader": trader, "risk": risk},
    }
