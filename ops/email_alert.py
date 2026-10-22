# -*- coding: utf-8 -*-
"""AIQ 邮件告警发送端（由 check_system.ps1 在巡检异常时调用）。

用法:
    python email_alert.py [body_file]
    body_file 默认 data/logs/check_body.txt（巡检脚本写入的纯文本正文）

配置（从本目录 .env 读取，缺失任一项则记 SKIP 日志后退出 0）:
    MAIL_SMTP_HOST   如 smtp.qq.com
    MAIL_SMTP_PORT   465(隐式 SSL) 或 587/25(STARTTLS)
    MAIL_USER        发件邮箱
    MAIL_PASS        SMTP 授权码
    MAIL_TO          收件邮箱

所有结果（SKIP/SENT/ERROR）追加到 data/logs/email_alert.log。
"""
import os
import ssl
import smtplib
import sys
from datetime import datetime
from email.header import Header
from email.mime.text import MIMEText
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV_FILE = ROOT / ".env"
LOG_FILE = ROOT / "data" / "logs" / "email_alert.log"


def log(msg: str) -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


def load_env(path: Path) -> dict:
    env = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                env[key.strip()] = val.strip()
    return env


def main() -> int:
    body_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "logs" / "check_body.txt"

    env = load_env(ENV_FILE)
    host = env.get("MAIL_SMTP_HOST", "")
    port_raw = env.get("MAIL_SMTP_PORT", "") or "465"
    try:
        port = int(port_raw)
    except ValueError:
        port = 465
    user = env.get("MAIL_USER", "")
    pwd = env.get("MAIL_PASS", "")
    to = env.get("MAIL_TO", "")

    missing = [k for k, v in
               (("MAIL_SMTP_HOST", host), ("MAIL_USER", user), ("MAIL_PASS", pwd), ("MAIL_TO", to))
               if not v]
    if missing:
        log(f"SKIP 缺少配置: {','.join(missing)}（在 .env 填写 MAIL_* 后告警链路自动生效）")
        return 0

    try:
        body = body_path.read_text(encoding="utf-8", errors="replace") if body_path.exists() else "(无正文)"
        msg = MIMEText(body, "plain", "utf-8")
        msg["Subject"] = Header(f"AIQ 巡检告警 {datetime.now():%Y-%m-%d %H:%M}", "utf-8")
        msg["From"] = user
        msg["To"] = to

        if port == 465:
            server = smtplib.SMTP_SSL(host, port, timeout=20,
                                      context=ssl.create_default_context())
        else:
            server = smtplib.SMTP(host, port, timeout=20)
            server.starttls(context=ssl.create_default_context())
        try:
            server.login(user, pwd)
            server.sendmail(user, [addr.strip() for addr in to.split(",") if addr.strip()],
                            msg.as_string())
        finally:
            try:
                server.quit()
            except Exception:
                pass
        log(f"SENT -> {to} | {body[:150]}")
        return 0
    except Exception as exc:  # noqa: BLE001 —— 告警失败必须留痕但不得抛出影响调用方
        log(f"ERROR {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
