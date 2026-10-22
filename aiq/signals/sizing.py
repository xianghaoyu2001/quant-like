"""仓位语义单一实现（实盘 AggregateStage / 回放 replay / 回测引擎共用）。

P（2026-08-16 D 项 parity 根治）：此前三处各算各的——实盘按 regime 覆盖
position_frac 并做熊市宽度减半、回放只传 regime 的 position_frac（无减半）、
引擎敞口用基础 max_positions 且按 pf×N 投满（不看候选数）。回测系统性
偏离实盘行为，A/B 结论失真。现在三处全部消费本函数。
"""

from __future__ import annotations

from aiq.signals.regime import regime_params

_SIZING_KEYS = ("position_frac", "max_frac", "max_positions")


def effective_sizing(cfg: dict, regime: str, breadth: float | None,
                     overrides: dict | None = None) -> dict:
    """返回 {position_frac, max_positions, max_frac}。

    - position_frac：regime 覆盖（牛 0.08 / 熊 0.03，见 config signals.regime）；
      熊市且当日宽度 <40% 时再减半（bear_width_halving）。
    - max_positions：regime 覆盖（牛 10 / 熊 6 / 中性 = risk_rules 基础值）。
    - max_frac：单只上限（regime_params 同源）。

    overrides：可选的分轨/分板参数注入（如
      {"position_frac": 0.0625, "max_positions": 6}）。解析顺序固定为
      **regime 表 → overrides → 熊市宽度减半**：注入值优先于 regime 表（分轨
      sleeve 是比 regime 更外层的口径），但**仍受熊市宽度减半约束**（风险控制
      不被绕过）。只接受 position_frac / max_frac / max_positions 三个键，
      值为 None 的键忽略。旧调用（不传 overrides）行为逐字不变。
    """
    rp = regime_params(cfg, regime)
    if overrides:
        for k in _SIZING_KEYS:
            v = overrides.get(k)
            if v is None:
                continue
            rp[k] = int(v) if k == "max_positions" else float(v)
    pf = float(rp["position_frac"])
    if (bool(cfg.get("signals", {}).get("bear_width_halving", True))
            and regime == "bear" and breadth is not None and breadth < 0.40):
        pf *= 0.5
    return {"position_frac": pf,
            "max_positions": int(rp["max_positions"]),
            "max_frac": float(rp["max_frac"])}
