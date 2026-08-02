"""LLM 成本追踪与预算熔断。

DeepSeek 按 token 计费；此前 llm_tokens/latency_ms 列建了但从不写入，
每日花费完全不可见。本模块：
  1. CostTracker 挂到 DeepSeekClient.usage_hook，实时累计 token/费用；
  2. 按日落库 llm_cost_daily（面板"成本"页展示）；
  3. over_budget() 供周期管线在新闻/智能体阶段前做预算熔断。
"""

from __future__ import annotations

import logging
import threading
import time

from aiq.config import get_secret  # noqa: F401  （保持密钥读取纪律）

logger = logging.getLogger(__name__)

# 默认价格（元 / 百万 token；DeepSeek 官方 API 价，可用 llm.price_* 覆盖）
DEFAULT_PRICE_IN = 2.0
DEFAULT_PRICE_OUT = 8.0


class CostTracker:
    """进程内累计器；线程安全（DeepSeek 并发调用共享同一 client）。"""

    def __init__(self, store=None, date: str | None = None,
                 price_in: float = DEFAULT_PRICE_IN,
                 price_out: float = DEFAULT_PRICE_OUT):
        self.store = store
        self.date = date
        self.price_in = price_in
        self.price_out = price_out
        self._lock = threading.Lock()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0
        self.cost_rmb = 0.0

    def hook(self, model: str, prompt_tokens: int, completion_tokens: int) -> None:
        """DeepSeekClient.usage_hook 回调。"""
        cost = (prompt_tokens * self.price_in + completion_tokens * self.price_out) / 1e6
        with self._lock:
            self.prompt_tokens += int(prompt_tokens or 0)
            self.completion_tokens += int(completion_tokens or 0)
            self.calls += 1
            self.cost_rmb += cost
        if self.store is not None and self.date is not None:
            try:
                self.store.add_llm_cost(self.date, model, int(prompt_tokens or 0),
                                        int(completion_tokens or 0), cost)
            except Exception as e:  # noqa: BLE001
                logger.warning("LLM 成本落库失败: %s", e)

    def snapshot(self) -> dict:
        with self._lock:
            return {"date": self.date, "prompt_tokens": self.prompt_tokens,
                    "completion_tokens": self.completion_tokens,
                    "calls": self.calls, "cost_rmb": self.cost_rmb}


def make_tracker(cfg: dict, store) -> CostTracker:
    """按配置构建 tracker（价格可配）。"""
    from aiq.common.timezone import now
    llm = cfg.get("llm", {})
    return CostTracker(store=store, date=now().strftime("%Y-%m-%d"),
                       price_in=float(llm.get("price_per_1m_input", DEFAULT_PRICE_IN)),
                       price_out=float(llm.get("price_per_1m_output", DEFAULT_PRICE_OUT)))


def daily_cost(store, date: str | None = None) -> float:
    """当日累计费用（元），读库。"""
    from aiq.common.timezone import now
    d = date or now().strftime("%Y-%m-%d")
    row = store.query_one(
        "SELECT SUM(cost_rmb) AS c FROM llm_cost_daily WHERE date=?", (d,))
    return float(row["c"]) if row and row["c"] else 0.0


def over_budget(cfg: dict, store, date: str | None = None) -> bool:
    """当日 LLM 花费是否超过预算（预算 <=0 表示不限制）。"""
    budget = float(cfg.get("llm", {}).get("daily_budget_rmb", 0.0))
    if budget <= 0:
        return False
    return daily_cost(store, date) >= budget
