"""LLM/ML 分隔离回归测试（P：大模型打分必须独立，防锚定/回声）。

纪律：多智能体/浅层裁定/新闻情绪的 LLM 上下文一律不得出现任何 ML 模型分
（含归一化分）；隔离从\"约定传 None\"升级为\"结构无字段\"。
"""

from __future__ import annotations

import pandas as pd
import pytest


def test_analysis_context_has_no_ml_field():
    """AnalysisContext 结构性无 ml_score 字段（隔离从约定升为结构）。"""
    from aiq.llm.agents_bridge import AnalysisContext
    ctx = AnalysisContext(symbol="600519")
    assert not hasattr(ctx, "ml_score"), "AnalysisContext 不得存在 ml_score 字段"


def test_fmt_ctx_no_ml_score_in_prompt_context():
    """智能体上下文文本不得包含任何 ML/模型评分字样。"""
    from aiq.llm.agents_local import _fmt_ctx
    bars = pd.DataFrame({
        "trade_date": pd.bdate_range("2026-06-01", periods=80),
        "open": [10.0] * 80, "high": [10.5] * 80, "low": [9.5] * 80,
        "close": [10.0 + i * 0.01 for i in range(80)],
        "volume": [1000.0] * 80,
    })
    news = pd.DataFrame({"publish_time": ["2026-07-01T09:00:00"],
                         "title": ["公告"], "content": ["中性内容"]})
    out = _fmt_ctx({"symbol": "600519", "bars": bars, "news": news,
                    "fundamentals": None, "news_score": 0.1,
                    "extra": {"_up_to": "2026-07-31T15:00:00"}})
    for banned in ("ML", "ml", "模型分", "算法分", "预测分", "评分", "score", "Score"):
        assert banned not in out, f"智能体上下文泄漏 ML 相关字样: {banned}"


def test_shallow_system_no_ml_reference():
    """浅层裁定系统提示词不得引用 ML 评分（指令要求模型使用看不到的信号）。"""
    from aiq.pipeline import stages
    for banned in ("ML", "模型分", "算法分", "评分"):
        assert banned not in stages._SHALLOW_SYSTEM, \
            f"浅层裁定系统提示词引用 {banned}"


def test_bridge_payload_has_no_ml():
    """LocalChainPort 传给本地链的 payload 不含 ml_score 键。"""
    from aiq.llm.agents_bridge import AnalysisContext, LocalChainPort
    ctx = AnalysisContext(symbol="600519", news_score=0.1)
    # 直接检查 run() 构造的 payload：通过 patch run_local_chain 捕获
    captured = {}

    class _FakeClient:
        pass

    def _fake_chain(client, payload):
        captured["payload"] = payload
        return {"action": "hold", "conviction": 0.5, "reasoning": "r",
                "agent_notes": {}}

    port = LocalChainPort(_FakeClient())
    port._local = type("M", (), {"run_local_chain": staticmethod(_fake_chain)})()
    port.run(ctx)
    assert "ml_score" not in captured["payload"], "bridge payload 泄漏 ml_score"
