"""微信官方通道直推 —— iLink Bot API（ilinkai.weixin.qq.com）。

官方协议要点（来源：微信 iLink 开放文档 / openclaw-weixin 逆向）：
  - 发送：POST {base}/ilink/bot/sendmessage
  - 认证头：AuthorizationType=ilink_bot_token + Authorization=Bearer <bot_token>
  - X-WECHAT-UIN：随机 4 字节 → uint32 十进制串 → base64，每次请求重新生成
  - 主动推送必须有有效 context_token：只有 getupdates 长轮询收到用户上行消息
    后才能获得（仅扫码不会生成）。本模块用 poll_forever() 后台长轮询，把
    最近一条入站消息的 context_token + from_user_id 缓存到 weixin_context.json。
  - 请求头 iLink-App-Id / iLink-App-ClientVersion、base_info.bot_agent 为 2.x 要求。

⚠ 发送真实消息前须征得用户同意。
"""

from __future__ import annotations

import base64
import json
import logging
import os
import random
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import requests

from aiq.config import get_secret, load_env

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://ilinkai.weixin.qq.com"
CHANNEL_VERSION = "2.4.3"
APP_CLIENT_VERSION = "132099"
BOT_AGENT = "weixin-ClawBot-API/1.0.1 (python)"


@dataclass
class PushResult:
    ok: bool
    detail: str


def _uin_header() -> str:
    """随机 4 字节 → uint32 → 十进制字符串 → base64。"""
    uin = random.getrandbits(32)
    return base64.b64encode(str(uin).encode()).decode()


def _default_context_file() -> Path:
    """context_token 缓存放数据目录（便携版=exe 旁 data/，避免硬编码 D: 盘失效）。"""
    try:
        from aiq.config import load_config
        cfg = load_config()
        return Path(cfg["paths"]["data_dir"]) / "weixin_context.json"
    except Exception:  # noqa: BLE001
        return Path(get_secret("AIQ_DATA_DIR", "D:/ai-quant-data")) / "weixin_context.json"


class WeixinChannel:
    def __init__(self, base_url: str | None = None, token: str | None = None,
                 chat_id: str | None = None,
                 context_file: str | Path | None = None):
        load_env()  # 独立进程（面板/脚本）直接构造时也确保 .env 已加载
        self.base_url = (base_url or get_secret("WEIXIN_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.token = token or get_secret("WEIXIN_TOKEN")
        self.chat_id = chat_id or get_secret("WEIXIN_CHAT_ID")
        self.context_file = Path(context_file) if context_file else _default_context_file()
        if not self.token:
            raise RuntimeError("缺少 WEIXIN_TOKEN（.env 配置）")

    # ---------- 请求头 ----------
    def _headers(self) -> dict:
        return {
            "Content-Type": "application/json",
            "AuthorizationType": "ilink_bot_token",
            "Authorization": f"Bearer {self.token}",
            "X-WECHAT-UIN": _uin_header(),
            "iLink-App-Id": "bot",
            "iLink-App-ClientVersion": APP_CLIENT_VERSION,
        }

    def _base_info(self) -> dict:
        return {"channel_version": CHANNEL_VERSION, "bot_agent": BOT_AGENT}

    # ---------- context_token 缓存 ----------
    def load_context(self) -> dict | None:
        """读取缓存：{"context_token": ..., "chat_id": ..., "updated_at": ...}。"""
        try:
            if self.context_file.exists():
                data = json.loads(self.context_file.read_text(encoding="utf-8"))
                if data.get("context_token"):
                    return data
        except Exception as e:  # noqa: BLE001
            logger.warning("读取 context_token 缓存失败: %s", e)
        return None

    def load_context_token(self) -> str | None:
        ctx = self.load_context()
        return (ctx or {}).get("context_token")

    def save_context(self, context_token: str, chat_id: str | None = None) -> None:
        """持久化最近入站会话（context_token + 发件人）。chat_id 变化时同步 .env。

        tmp + os.replace 原子写（P2-4）：避免并发读到半写文件。

        P（2026-08-07 HuntSignals 修复）：白名单检查前移到写缓存**之前**——
        原实现先无条件写缓存（send_message 的 to_id 优先读缓存 chat_id），
        陌生人发消息即覆盖缓存为陌生会话、后续推送全部劫持，白名单只拦 .env
        改写形同虚设。仅当已绑定为空（首次绑定）或 chat_id 与既有绑定一致
        （正常刷新）才接受；陌生人消息只记录日志、不写任何状态。
        """
        if chat_id and chat_id != (self.chat_id or ""):
            if self.chat_id:
                logger.warning("拒绝未授权 chat_id 劫持推送目标: %s（已绑定=%s）",
                               chat_id, self.chat_id)
                return
            self.chat_id = chat_id
        try:
            self.context_file.parent.mkdir(parents=True, exist_ok=True)
            data = {"context_token": context_token,
                    "chat_id": chat_id or self.chat_id or "",
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
            tmp = self.context_file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.context_file)
            logger.info("已缓存微信会话 context_token（chat_id=%s）", data["chat_id"])
        except Exception as e:  # noqa: BLE001
            logger.warning("保存 context_token 失败: %s", e)
            return
        # chat_id 变化时同步写回 .env，让面板/CLI 推送一致
        if chat_id and chat_id != (self.chat_id or ""):
            self.chat_id = chat_id
            try:
                from aiq.config import ENV_PATH
                path = ENV_PATH
                if path.exists():
                    lines = path.read_text(encoding="utf-8").splitlines()
                    out, replaced = [], False
                    for line in lines:
                        if line.startswith("WEIXIN_CHAT_ID="):
                            out.append(f"WEIXIN_CHAT_ID={chat_id}")
                            replaced = True
                        else:
                            out.append(line)
                    if not replaced:
                        out.append(f"WEIXIN_CHAT_ID={chat_id}")
                    path.write_text("\n".join(out) + "\n", encoding="utf-8")
                    logger.info("WEIXIN_CHAT_ID 已同步到 .env: %s", chat_id)
            except Exception as e:  # noqa: BLE001
                logger.warning("同步 WEIXIN_CHAT_ID 到 .env 失败: %s", e)

    def clear_context(self) -> None:
        """登录新 token 后清除旧会话缓存（旧 context_token 已失效）。"""
        try:
            self.context_file.unlink(missing_ok=True)
            logger.info("已清除旧微信会话缓存: %s", self.context_file)
        except Exception as e:  # noqa: BLE001
            logger.warning("清除微信会话缓存失败: %s", e)

    # ---------- 长轮询收消息（激活会话的关键） ----------
    def get_updates(self, cursor: str = "") -> tuple[list, str]:
        """POST getupdates 长轮询（服务器 hold ~35s）。返回 (msgs, new_cursor)。"""
        body = {"get_updates_buf": cursor, "base_info": self._base_info()}
        resp = requests.post(f"{self.base_url}/ilink/bot/getupdates",
                             headers=self._headers(), json=body, timeout=45)
        data = resp.json()
        if data.get("errcode", 0) != 0:
            raise RuntimeError(f"getupdates errcode={data.get('errcode')} {data.get('errmsg', '')}")
        msgs = data.get("msgs") or []
        new_cursor = data.get("get_updates_buf") or cursor
        return msgs, new_cursor

    def handle_inbound_message(self, msg: dict) -> str | None:
        """处理一条入站消息：提取 from_user_id/context_token 并缓存。返回文本。"""
        try:
            text = ""
            items = msg.get("item_list") or []
            for it in items:
                if it.get("type") == 1:
                    text = (it.get("text_item") or {}).get("text", "") or text
            from_id = msg.get("from_user_id") or ""
            ctx = msg.get("context_token") or ""
            if ctx:
                self.save_context(ctx, from_id)
                logger.info("收到微信消息 from=%s: %s", from_id, text[:80])
            return text or None
        except Exception as e:  # noqa: BLE001
            logger.warning("处理入站消息失败: %s", e)
            return None

    def poll_forever(self, stop_event: threading.Event | None = None,
                     on_message=None, log_every: int = 30) -> None:
        """后台长轮询主循环：持续 getupdates，缓存 context_token。
        stop_event 置位时退出；on_message(text, msg) 可选回调。"""
        stop = stop_event or threading.Event()
        cursor = ""
        idle = 0
        while not stop.is_set():
            try:
                msgs, cursor = self.get_updates(cursor)
                if msgs:
                    idle = 0
                    for m in msgs:
                        text = self.handle_inbound_message(m)
                        if text and on_message:
                            try:
                                on_message(text, m)
                            except Exception:  # noqa: BLE001
                                logger.exception("on_message 回调失败")
                else:
                    idle += 1
                    if idle % log_every == 0:
                        logger.info("微信长轮询空闲（第 %d 轮，cursor 有效）", idle)
            except requests.RequestException as e:
                logger.warning("微信长轮询网络异常，5 秒后重试: %s", e)
                stop.wait(5)
            except Exception as e:  # noqa: BLE001
                logger.warning("微信长轮询异常，5 秒后重试: %s", e)
                stop.wait(5)

    # ---------- 发送 ----------
    def send_message(self, text: str, context_token: str | None = None,
                     to_user_id: str | None = None) -> PushResult:
        ctx = self.load_context()
        ctx_token = context_token or (ctx or {}).get("context_token")
        to_id = to_user_id or (ctx or {}).get("chat_id") or self.chat_id
        if not ctx_token:
            return PushResult(False, "无有效 context_token：请先在微信里给机器人发一条消息激活会话（调度器会自动捕获并缓存）")
        if not to_id:
            return PushResult(False, "缺少 WEIXIN_CHAT_ID（.env 配置）")
        msg: dict = {
            "from_user_id": "",   # 规范要求：空串
            "to_user_id": to_id,
            "client_id": f"aiq-{uuid.uuid4().hex}",  # 每次发送唯一，规范要求
            "message_type": 2,    # BOT 发出
            "message_state": 2,   # FINISH（完整消息）
            "context_token": ctx_token,
            "item_list": [{"type": 1, "text_item": {"text": text}}],
        }
        body = {"base_info": self._base_info(), "msg": msg}
        url = f"{self.base_url}/ilink/bot/sendmessage"
        # 网络错误/5xx 指数退避重试（P2-4）；context_token 失效（-14）清缓存提示重新激活
        last_err = "发送失败"
        for attempt in range(3):
            try:
                resp = requests.post(url, headers=self._headers(), json=body, timeout=20)
                text_resp = resp.text[:300]
                logger.info("sendmessage -> %s %s", resp.status_code, text_resp)
                if resp.status_code in (200, 201, 202):
                    try:
                        data = resp.json()
                    except Exception:  # noqa: BLE001
                        data = {}
                    if data.get("errcode", 0) == -14 or data.get("ret") == -2:
                        # -14 会话过期 / -2 prepare failed（会话无效的典型表现）
                        self.clear_context()
                        return PushResult(False, "微信会话已失效（-14/-2），请重新扫码登录并给机器人发一条消息激活")
                    if data.get("errcode", 0) != 0:
                        last_err = f"errcode={data.get('errcode')} {data.get('errmsg', '')}"
                    elif data.get("ret") not in (None, 0):
                        last_err = f"ret={data.get('ret')} {data.get('errmsg', '')}"
                    else:
                        return PushResult(True, text_resp)
                else:
                    last_err = f"HTTP {resp.status_code}: {text_resp}"
            except requests.RequestException as e:
                last_err = f"请求异常: {e}"
            if attempt < 2:
                time.sleep(2 ** attempt)
        return PushResult(False, last_err)

    def push(self, title: str, text: str) -> PushResult:
        content = f"{title}\n{text}" if title else text
        return self.send_message(content)
