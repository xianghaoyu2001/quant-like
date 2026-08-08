"""持仓风控卖出规则测试（用户关注：连续下跌持仓卖不出）。"""

from __future__ import annotations

from aiq.signals.risk_rules import holding_risk_sell as _holding_risk_sell


def _recs() -> list[dict]:
    return [
        {"symbol": "600519", "ml_score": 0.10, "action": "hold", "confidence": 0.5,
         "final_score": 0.4, "reasons": []},
        {"symbol": "688981", "ml_score": 0.80, "action": "buy", "confidence": 0.6,
         "final_score": 0.7, "reasons": []},
        {"symbol": "600000", "ml_score": 0.05, "action": "hold", "confidence": 0.4,
         "final_score": 0.3, "reasons": []},
    ]


def test_holding_low_ml_forced_sell():
    """持仓股 ML 分垫底（<0.25）→ 强制卖出建议（不依赖 LLM 裁定）。"""
    recs = _recs()
    out = _holding_risk_sell(recs, {"600519"}, threshold=0.25)
    by = {r["symbol"]: r for r in out}
    assert by["600519"]["action"] == "sell"          # 持仓 + 低分 → 卖出
    assert any("持仓风控" in r for r in by["600519"]["reasons"])
    assert by["600519"]["confidence"] <= 0.3


def test_non_holding_low_ml_untouched():
    """非持仓股低分不触发风控（保持原 action）。"""
    recs = _recs()
    out = _holding_risk_sell(recs, {"600519"}, threshold=0.25)
    by = {r["symbol"]: r for r in out}
    assert by["600000"]["action"] == "hold"          # 非持仓，不强制卖


def test_holding_high_ml_untouched():
    """持仓股 ML 分高 → 风控不干预。"""
    recs = _recs()
    out = _holding_risk_sell(recs, {"688981"}, threshold=0.25)
    by = {r["symbol"]: r for r in out}
    assert by["688981"]["action"] == "buy"
