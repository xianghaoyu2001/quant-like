"""DeepSeek 客户端（OpenAI 兼容）：429 退避、JSON 输出、思考模式。

密钥只从 .env 读取（经 aiq.config.get_secret）。
"""

from __future__ import annotations

import json
import logging
from typing import Any

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from aiq.config import get_secret

logger = logging.getLogger(__name__)

_MAX_OUTPUT = 8192


class LLMUnavailable(RuntimeError):
    """LLM 账号级不可用（401 未授权 / 402 欠费 / 403 禁止）——**不要重试**。

    P1-9（2026-10-25 审查，已复核·证实）：2026-09-28 起 DeepSeek 402 欠费，
    3,202 次调用全失败却只留 WARNING、周期仍记 ok，每轮照打 200~600 次注定失败的
    请求（单周期被拖到 25 分钟），静默停摆 26 天。旧代码没有 402 熔断——仅有的
    成本预算熔断对 402 无效（失败调用不产生费用，永远触发不了）。
    """


class DeepSeekClient:
    def __init__(self, base_url: str, model: str, api_key: str | None = None,
                 thinking_mode: bool = True, timeout_s: float = 60.0, max_retries: int = 3):
        from openai import OpenAI
        self.api_key = api_key or get_secret("DEEPSEEK_API_KEY")
        if not self.api_key:
            raise RuntimeError("缺少 DEEPSEEK_API_KEY（请在 .env 配置）")
        self.client = OpenAI(base_url=base_url, api_key=self.api_key, timeout=timeout_s)
        self.model = model
        self.thinking_mode = thinking_mode
        self.max_retries = max_retries
        self.usage_hook = None  # Callable[[model, prompt_tokens, completion_tokens], None]

    @staticmethod
    def _should_retry(exc: BaseException) -> bool:
        from openai import RateLimitError
        if isinstance(exc, RateLimitError):
            return True
        from openai import APIStatusError
        if isinstance(exc, APIStatusError) and exc.status_code >= 500:
            return True
        return False

    def probe(self) -> None:
        """1-token 探活：账号级不可用（401/402/403）立即抛 `LLMUnavailable`。

        用途：每周期在做几百次情绪打分之前先花 1 个 token 确认账号活着，
        避免把"注定失败"的请求打满整轮（P1-9）。
        """
        from openai import APIStatusError

        try:
            self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "ok"}],
                max_tokens=1,
            )
        except APIStatusError as e:  # noqa: PERF203
            code = getattr(e, "status_code", None)
            if code in (401, 402, 403):
                raise LLMUnavailable(
                    f"LLM 账号不可用 HTTP {code}: {str(e)[:120]}") from e
            raise

    def chat(self, system: str, user: str, json_mode: bool = False,
             temperature: float | None = None,
             thinking_mode: bool | None = None) -> str:
        """调用 DeepSeek，返回文本（json_mode 时返回原始 JSON 字符串）。

        thinking_mode 可逐调用覆盖实例级设置：5 角色链的中间角色
        （分析师/研究员/交易员）关思考可省 ~60% 延迟与成本，最终裁定保留思考。
        """
        use_thinking = self.thinking_mode if thinking_mode is None else thinking_mode
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages,
                                  "max_tokens": _MAX_OUTPUT}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if temperature is not None and not use_thinking:
            kwargs["temperature"] = temperature
        if use_thinking:
            # 思考模式参数；若 API 拒绝则回退不带该参数
            kwargs["extra_body"] = {"thinking": {"type": "enabled"}}

        @retry(retry=retry_if_exception(self._should_retry),
               stop=stop_after_attempt(self.max_retries),
               wait=wait_exponential(multiplier=1, max=30), reraise=True)
        def _call(model: str) -> str:
            kwargs["model"] = model
            try:
                resp = self.client.chat.completions.create(**kwargs)
            except Exception as e:
                if "thinking" in str(e) and self.thinking_mode:
                    logger.warning("思考模式参数被拒绝，重试关闭思考模式: %s", e)
                    kwargs.pop("extra_body", None)
                    resp = self.client.chat.completions.create(**kwargs)
                else:
                    raise
            # P1 成本追踪：usage 经 hook 上报（挂 CostTracker 即开启）
            try:
                if self.usage_hook is not None and getattr(resp, "usage", None) is not None:
                    u = resp.usage
                    self.usage_hook(model, int(getattr(u, "prompt_tokens", 0) or 0),
                                    int(getattr(u, "completion_tokens", 0) or 0))
            except Exception as e:  # noqa: BLE001
                logger.debug("usage hook 失败（不影响调用）: %s", e)
            return resp.choices[0].message.content or ""

        return _call(self.model)

    def complete_json(self, system: str, user: str) -> dict:
        """返回解析后的 JSON 字典；解析失败抛 ValueError。"""
        raw = self.chat(system, user, json_mode=True)
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            # 尝试提取第一个 { ... }
            start, end = raw.find("{"), raw.rfind("}")
            if start >= 0 and end > start:
                try:
                    return json.loads(raw[start:end + 1])
                except json.JSONDecodeError:
                    pass
            raise ValueError(f"DeepSeek 返回非 JSON: {raw[:200]}") from e
