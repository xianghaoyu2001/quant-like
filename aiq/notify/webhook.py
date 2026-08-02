"""通知通道（P2）：微信之外支持通用 Webhook（钉钉/企业微信/Server酱）。

微信 iLink 是主通道；webhook 作为备胎/多通道（可同时启用）。
配置：push.webhook_url（POST JSON {"title": ..., "text": ...}）。
"""

from __future__ import annotations

import json
import logging

import requests

logger = logging.getLogger(__name__)


class WebhookChannel:
    """通用 Webhook 通道：POST JSON。"""

    def __init__(self, url: str, timeout: float = 10.0):
        self.url = url
        self.timeout = timeout

    @property
    def ok(self) -> bool:
        return True

    def push(self, title: str, text: str) -> "WebhookResult":
        try:
            resp = requests.post(self.url, json={"title": title, "text": text},
                                 timeout=self.timeout)
            ok = resp.status_code < 400
            if not ok:
                logger.warning("webhook 推送失败: HTTP %s %s", resp.status_code, resp.text[:200])
            return WebhookResult(ok=ok, msg=f"HTTP {resp.status_code}")
        except Exception as e:  # noqa: BLE001
            logger.warning("webhook 推送异常: %s", e)
            return WebhookResult(ok=False, msg=str(e))


class WebhookResult:
    def __init__(self, ok: bool, msg: str = ""):
        self.ok = ok
        self.msg = msg

    def __repr__(self) -> str:
        return f"WebhookResult(ok={self.ok}, msg={self.msg})"


def push_webhook(cfg: dict, title: str, text: str) -> WebhookResult | None:
    """按配置推送 webhook；未配置返回 None（不推送）。"""
    url = (cfg.get("push", {}) or {}).get("webhook_url") or ""
    if not url:
        return None
    return WebhookChannel(url).push(title, text)
