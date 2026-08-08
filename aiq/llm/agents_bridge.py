"""AgentPort —— 多智能体分析的统一接口。

流水线只依赖本接口，不感知底层实现：当前统一使用本地 5 角色链
（agents_local.py）；vendored TradingAgents-CN 适配器为历史空壳，已移除（P3-7）。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

logger = logging.getLogger(__name__)


@dataclass
class AnalysisContext:
    symbol: str
    name: str = ""
    bars: Any = None            # as-of 日线 DataFrame
    news: Any = None            # as-of 新闻 DataFrame
    fundamentals: Any = None    # as-of 基本面 DataFrame
    # 刻意没有 ml_score 字段（P：LLM/ML 分隔离从"约定"升为"结构"）——
    # 多智能体必须独立基于新闻/基本面/价格判断，任何 ML 模型分（含归一化分）
    # 都不允许进入 LLM 上下文，否则辩论只是模型得分的回声（锚定/回声）
    news_score: float | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class AgentVerdict:
    symbol: str
    action: str                  # buy / hold / sell
    conviction: float            # 0..1
    reasoning: str
    agent_notes: dict = field(default_factory=dict)


class AgentPort(Protocol):
    def run(self, ctx: AnalysisContext) -> AgentVerdict: ...


class BridgeUnavailable(Exception):
    pass


class LocalChainPort:
    def __init__(self, client):
        from aiq.llm import agents_local
        self._client = client
        self._local = agents_local

    def run(self, ctx: AnalysisContext) -> AgentVerdict:
        result = self._local.run_local_chain(self._client, {
            "symbol": ctx.symbol, "name": ctx.name, "bars": ctx.bars,
            "news": ctx.news, "fundamentals": ctx.fundamentals,
            "news_score": ctx.news_score,
            "extra": ctx.extra,
        })
        return AgentVerdict(symbol=ctx.symbol, action=result["action"],
                            conviction=result["conviction"],
                            reasoning=result["reasoning"],
                            agent_notes=result.get("agent_notes", {}))


class TradingAgentsCNPort:
    """适配 vendored TradingAgents-CN（若其 import 成功）。

    历史空壳：run() 实际从未调用 TradingAgents，统一走本地 5 角色链（P3-7）。
    保留类仅用于向后兼容 get_agent_port 的选择逻辑。
    """

    def __init__(self, client):
        self._client = client
        self._imported = False

    def run(self, ctx: AnalysisContext) -> AgentVerdict:
        raise BridgeUnavailable("TradingAgents-CN 适配器已停用（统一本地链）")


def get_agent_port(client) -> AgentPort:
    """统一返回本地 5 角色链端口（TradingAgents-CN 为空壳，已移除，P3-7）。"""
    return LocalChainPort(client)
