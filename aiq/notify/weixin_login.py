"""iLink 微信 Bot 扫码登录流程。

流程：get_bot_qrcode → 用户微信扫码 → 轮询 get_qrcode_status → confirmed →
保存新 bot_token 到 .env（WEIXIN_TOKEN）。
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import requests

from aiq.config import get_secret, load_env
from aiq.notify.weixin_channel import DEFAULT_BASE_URL, WeixinChannel, _uin_header

logger = logging.getLogger(__name__)


def _headers(token: str | None = None) -> dict:
    """请求头；token 为 None 且环境无 token 时不带 Authorization（P2-5 无 token 尝试）。"""
    load_env()
    token = token or get_secret("WEIXIN_TOKEN")
    h = {
        "Content-Type": "application/json",
        "X-WECHAT-UIN": _uin_header(),
    }
    if token:
        h["AuthorizationType"] = "ilink_bot_token"
        h["Authorization"] = f"Bearer {token}"
    return h


def get_qrcode(base_url: str | None = None, token: str | None = None) -> tuple[str, str, str]:
    """获取登录二维码，返回 (qrcode, qr_url, base_url)。

    token 可省略：旧 token 失效时尝试无 token 获取（P2-5 解死锁；
    若 API 要求鉴权则抛错，由调用方引导"先发消息激活会话"）。
    """
    base_url = (base_url or get_secret("WEIXIN_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    r = requests.get(f"{base_url}/ilink/bot/get_bot_qrcode?bot_type=3",
                     headers=_headers(token), timeout=20)
    data = r.json()
    if data.get("ret", 0) != 0:
        raise RuntimeError(f"获取二维码失败: {data}")
    return data["qrcode"], data["qrcode_img_content"], base_url


def check_qrcode_status(qrcode: str, base_url: str | None = None,
                        token: str | None = None) -> dict:
    """轮询扫码状态；confirmed 时返回凭据 dict。"""
    base_url = (base_url or get_secret("WEIXIN_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    st = requests.get(f"{base_url}/ilink/bot/get_qrcode_status?qrcode={qrcode}",
                      headers=_headers(token), timeout=30)
    body = st.json()
    status = body.get("status") or (body.get("data", {}) or {}).get("status")
    cred = (body.get("credentials") or (body.get("data", {}) or {}).get("credentials") or {})
    # 凭据字段名/层级各版本 API 不一致：依次兜底 data.token / data.bot_token /
    # credentials.bot_token / 顶层 token（Claude 通道 account.json 用的是 token）。
    data = body.get("data") or {}
    token = (cred.get("bot_token") or cred.get("token")
             or data.get("bot_token") or data.get("token")
             or body.get("bot_token") or body.get("token"))
    if token:
        cred = dict(cred)
        cred["bot_token"] = token
    # 原始响应落盘便于排查，但脱敏（审计 Security F1：bot_token 明文落盘，
    # 可冒充机器人发消息伪造交易推送；每次轮询覆盖写入、永不清理）
    try:
        from aiq.config import load_config
        _raw_path = Path(load_config()["paths"]["data_dir"]) / "weixin_login_raw.json"
        _raw_path.parent.mkdir(parents=True, exist_ok=True)
        _safe = {k: ("***REDACTED***" if k in ("bot_token", "token", "credentials")
                     else v) for k, v in body.items()}
        _raw_path.write_text(str(_safe)[:4000], encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    return {"status": status, "credentials": cred, "raw": body,
            "baseurl": body.get("baseurl") or data.get("baseurl")}


def login(base_url: str | None = None, token: str | None = None,
          qr_save_path: str | Path | None = None, timeout_s: int = 180) -> dict:
    """执行扫码登录，返回新凭据 dict；成功时把 WEIXIN_TOKEN 写回 .env。"""
    from aiq.config import ENV_PATH

    load_env()
    base_url = (base_url or get_secret("WEIXIN_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    token = token or get_secret("WEIXIN_TOKEN")
    if not token:
        print("未配置 WEIXIN_TOKEN：将尝试无 token 获取二维码。"
              "若 API 要求鉴权，请先在微信里给机器人发一条消息激活会话后再试。")

    # 1. 获取二维码（无 token 也尝试，解 token 失效死锁，P2-5）
    try:
        qrcode, qr_url, base_url = get_qrcode(base_url, token=token)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            f"获取二维码失败（token 缺失或失效）：{e}\n"
            "请先在微信里给机器人发一条消息激活会话（调度器会自动捕获并缓存 "
            "context_token），再重试 aiq login") from e
    print("请在微信中扫描以下二维码完成登录：")
    print(qr_url)

    # 2. 生成二维码图片（便于扫码）
    if qr_save_path is not None:
        try:
            import qrcode as qrcode_lib
            img = qrcode_lib.make(qr_url)
            qr_save_path = Path(qr_save_path)
            qr_save_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(qr_save_path)
            print(f"二维码已保存: {qr_save_path}（用微信扫一扫打开）")
            try:
                import os
                os.startfile(str(qr_save_path))  # Windows 打开图片
            except Exception:  # noqa: BLE001
                pass
        except Exception as e:  # noqa: BLE001
            logger.warning("二维码图片生成失败: %s", e)

    # 3. 轮询扫码状态
    print("等待扫码确认（最长 180 秒）...")
    start = time.time()
    while time.time() - start < timeout_s:
        time.sleep(3)
        try:
            res = check_qrcode_status(qrcode, base_url, token=token)
        except (requests.RequestException, ValueError) as e:
            # 网络抖动/接口慢/响应非 JSON：不中断流程，下轮重试
            print(f"  状态查询失败，3 秒后重试: {e}")
            continue
        status = res["status"]
        print(f"  status: {status}")
        if status == "confirmed":
            cred = res["credentials"]
            bot_token = cred.get("bot_token")
            if not bot_token:
                print("原始响应:", str(res.get("raw", res))[:400])
                raise RuntimeError("confirmed 但未取到 bot_token")
            # 写回 .env
            _update_env_token(bot_token)
            new_base = res.get("baseurl")
            print(f"登录成功！bot_token 已写入 .env"
                  + (f"\n注意 base_url 变化: {new_base}" if new_base else ""))
            # 新会话：旧 context_token 已失效，清缓存并提示激活
            try:
                ch = WeixinChannel(base_url=base_url, token=bot_token)
                ch.clear_context()
            except Exception:  # noqa: BLE001
                pass
            print("提示：请在微信里给机器人发一条消息（如“你好”），"
                  "调度器会自动捕获并缓存 context_token，之后推送才能送达。")
            return {"bot_token": bot_token, "ilink_bot_id": cred.get("ilink_bot_id"),
                    "ilink_user_id": cred.get("ilink_user_id")}
        if status == "expired":
            raise RuntimeError("二维码已过期，请重新运行 aiq login")
    raise TimeoutError("扫码超时")


def _update_env_token(new_token: str) -> None:
    """把 WEIXIN_TOKEN 更新到 .env（保留其余键）。"""
    from aiq.config import ENV_PATH
    path = ENV_PATH
    if not path.exists():
        raise RuntimeError(f".env 不存在: {path}")
    lines = path.read_text(encoding="utf-8").splitlines()
    out = []
    replaced = False
    for line in lines:
        if line.startswith("WEIXIN_TOKEN="):
            out.append(f"WEIXIN_TOKEN={new_token}")
            replaced = True
        else:
            out.append(line)
    if not replaced:
        out.append(f"WEIXIN_TOKEN={new_token}")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f".env 已更新: {path}")
