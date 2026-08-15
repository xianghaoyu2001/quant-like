"""邮件告警通道（QQ/163 SMTP，标准库实现，无需代理）。

P（2026-08-06）：微信 iLink context_token 寿命约 3.5 小时且无续期，
失效后推送静默（用户收不到）。邮件 SMTP 国内直连可达——作为微信失效时的
兜底告警通道（"微信会话失效，请发消息激活"）。

配置（.env）：
  MAIL_SMTP_HOST=smtp.qq.com
  MAIL_SMTP_PORT=465
  MAIL_USER=<QQ 邮箱>
  MAIL_PASS=<SMTP 授权码，非登录密码>
  MAIL_TO=<收件邮箱，默认同 MAIL_USER>
"""

from __future__ import annotations

import logging
import os
import smtplib
from email.header import Header
from email.mime.text import MIMEText

logger = logging.getLogger(__name__)


def send_email(subject: str, text: str, html: str | None = None) -> tuple[bool, str]:
    """发送邮件。返回 (ok, detail)。html 提供时用 HTML 正文（表格等），text 作纯文本回退。"""
    # P（2026-08-14 修复）：独立进程（aiq push/脚本）直接调本函数时 .env 未加载，
    # os.environ 读不到 MAIL_* → 邮件兜底静默失效。先确保 .env 已注入。
    try:
        from aiq.config import load_env
        load_env()
    except Exception:  # noqa: BLE001
        pass
    host = os.environ.get("MAIL_SMTP_HOST", "smtp.qq.com")
    port = int(os.environ.get("MAIL_SMTP_PORT", "465"))
    user = os.environ.get("MAIL_USER", "").strip()
    pwd = os.environ.get("MAIL_PASS", "").strip()
    to = os.environ.get("MAIL_TO", "").strip() or user
    if not user or not pwd:
        return False, "邮件未配置（.env 缺 MAIL_USER/MAIL_PASS）"
    if not to:
        return False, "邮件未配置收件人（MAIL_TO）"
    body: MIMEText
    if html:
        body = MIMEText(html, "html", "utf-8")
    else:
        body = MIMEText(text, "plain", "utf-8")
    body["Subject"] = Header(subject, "utf-8")
    body["From"] = user
    body["To"] = to
    try:
        with smtplib.SMTP_SSL(host, port, timeout=20) as s:
            s.login(user, pwd)
            s.sendmail(user, [to], body.as_string())
        logger.info("邮件发送成功 -> %s（%s）", to, subject)
        return True, f"sent to {to}"
    except Exception as e:  # noqa: BLE001
        logger.warning("邮件发送失败: %s", e)
        return False, str(e)
