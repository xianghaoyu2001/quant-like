"""PPO 输出 → 符合整数股规则的调仓建议（只建议，不自动下单）。"""

from __future__ import annotations

import numpy as np

from aiq.common.constants import is_star_market, lot_increment, lot_size


def decode_target_weights(action, n_syms: int, max_weight: float) -> np.ndarray:
    """PPO 动作 → 目标权重向量（与 env.step 相同解码）。

    按比例缩放（不再 softmax 压缩——原实现使单只权重上限被压到 ~6%，
    与 max_weight 不符，Codex P1 修复）：单只权重可达 max_weight。
    返回形状 (n_syms+1,)：首位为现金权重，其余为各候选股权重。
    """
    a = np.clip(np.asarray(action, dtype=np.float32), 0, max_weight)
    total_cap = min(1.0, max_weight * n_syms)
    s = float(a.sum())
    w = np.zeros(n_syms + 1, dtype=np.float32)
    if s <= 1e-9:
        w[0] = 1.0
        return w
    stock_w = np.minimum(a / s * total_cap, max_weight)
    cash = 1.0 - float(stock_w.sum())
    if cash < 0:  # 极端：多数动作顶到上限
        stock_w = stock_w * (1.0 / float(stock_w.sum()))
        cash = 0.0
    w[0] = cash
    w[1:] = stock_w
    return w


def advise(target_weights: dict[str, float], current_weights: dict[str, float],
           prices: dict[str, float], total_capital: float,
           adjust_threshold: float = 0.05) -> list[dict]:
    """比较目标权重与当前权重，输出需要买卖的调仓建议。

    target_weights: {symbol: 目标权重}
    current_weights: {symbol: 当前权重}
    返回 [{symbol, action, delta_weight, target_qty}]，按 |delta| 降序。
    """
    all_syms = set(target_weights) | set(current_weights)
    suggestions = []
    for sym in all_syms:
        tw = target_weights.get(sym, 0.0)
        cw = current_weights.get(sym, 0.0)
        delta = tw - cw
        if abs(delta) < adjust_threshold:
            continue
        price = prices.get(sym)
        if not price or price <= 0:
            continue
        target_value = tw * total_capital
        current_value = cw * total_capital
        diff_value = target_value - current_value
        qty = int(abs(diff_value) / price)
        if qty <= 0:
            continue
        if diff_value > 0:  # 买入
            if is_star_market(sym):
                qty = max(lot_size(sym), int(qty))          # 200 股起步，1 股递增
            else:
                qty = max(lot_size(sym), int(qty // 100) * 100)
            action = "buy"
        else:  # 卖出
            action = "sell"
        suggestions.append({
            "symbol": sym, "action": action, "delta_weight": round(delta, 4),
            "target_qty": qty, "price": price,
        })
    return sorted(suggestions, key=lambda x: abs(x["delta_weight"]), reverse=True)
