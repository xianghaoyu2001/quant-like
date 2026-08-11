"""统一推送入口：微信优先，失败自动邮件兜底（用户 2026-08-11 要求代码化）。

背景：微信 iLink context_token 寿命约 3.5h 且失效后推送静默丢失（用户无感知）
——全部推送调用点（周期信号/收盘总结/持仓异动）必须微信失败 → 邮件兜底，
且 push_log 双通道留痕（面板可查发送状态）。

用法：
    from aiq.notify.notifier import push_with_fallback
    ok = push_with_fallback(store, title, text)

实现：微信通道失败（会话失效/网络）→ 尝试 QQ/163 SMTP 邮件（.env MAIL_*）；
两条通道各自写 push_log；微信失败但邮件成功时降级告警日志。
"""
from __future__ import annotations

import hashlib
import logging

logger = logging.getLogger(__name__)


def push_with_fallback(store, title: str, text: str) -> bool:
    """微信推送，失败自动邮件兜底。返回是否至少一个通道成功。

    store: SqliteStore（写 push_log；None 时仅日志不留痕）。
    """
    from aiq.notify.weixin_channel import WeixinChannel
    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    now_iso = None
    try:
        from datetime import datetime
        now_iso = datetime.now().astimezone().isoformat()
    except Exception:  # noqa: BLE001
        pass

    try:
        result = WeixinChannel().push(title, text)
        if store is not None and now_iso:
            store.insert_push_log(now_iso, "weixin", title, text_hash,
                                  "ok" if result.ok else "failed")
        if result.ok:
            return True
    except Exception as e:  # noqa: BLE001
        result = None
        logger.warning("微信推送异常（转邮件兜底）: %s", e)

    # 微信失败/异常 → 邮件兜底
    try:
        from aiq.notify.email_channel import send_email
        ok, detail = send_email(title, text)
        if store is not None and now_iso:
            store.insert_push_log(now_iso, "email", title, text_hash,
                                  "ok" if ok else "failed")
        if ok:
            logger.warning("微信推送失败，已邮件兜底: %s",
                           getattr(result, "detail", None) or detail)
            return True
        logger.warning("微信与邮件兜底均失败: %s / %s",
                       getattr(result, "detail", None) or "异常", detail)
        return False
    except Exception as e:  # noqa: BLE001
        logger.warning("邮件兜底异常: %s", e)
        return False
