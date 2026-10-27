# -*- coding: utf-8 -*-
"""邮件通道端到端实测：核对环境变量可见性 + 真发一封。"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

print("== 1) 未加载配置前，os.environ 是否已有 MAIL_*")
for k in ("MAIL_SMTP_HOST", "MAIL_USER", "MAIL_PASS", "MAIL_TO"):
    v = os.environ.get(k)
    print(f"  {k:16s} {'有值' if v else '<空>'}")

print("\n== 2) 调用 aiq.config.load_config() 之后")
try:
    from aiq.config import load_config
    cfg = load_config()
    print("  load_config OK")
except Exception as e:  # noqa: BLE001
    print(f"  load_config 失败: {type(e).__name__}: {e}")
    cfg = None
for k in ("MAIL_SMTP_HOST", "MAIL_USER", "MAIL_PASS", "MAIL_TO"):
    v = os.environ.get(k)
    print(f"  {k:16s} {'有值（len %d）' % len(v) if v else '<空>'}")

print("\n== 3) 真发一封测试邮件")
from aiq.notify.email_channel import send_email

title = "AI量化-邮件通道自检"
text = ("这是一封自检邮件，用于确认 SMTP 通道端到端可用。\n"
        "若你收到本邮件，说明：\n"
        "  1) .env 的 MAIL_* 已被正确读取；\n"
        "  2) smtp.qq.com:465 SSL 连接与鉴权通过；\n"
        "  3) 收件地址可达（如在垃圾箱，请标记为「非垃圾」）。\n")
ok, detail = send_email(title, text)
print(f"  结果: ok={ok}  detail={detail}")
sys.exit(0 if ok else 1)
