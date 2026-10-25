# -*- coding: utf-8 -*-
"""数据源访问护栏：限制登录频率、被拉黑时快速失败。

## 为什么需要它（2026-10-24 事故）

抓分红数据时把 `bs.login()` 放进了**每只股票**的内层循环 → 5,535 次登录 →
baostock 把服务器与本机 IP **双双拉黑**（`10001011 黑名单用户`）。
`baostock_client.fetch_daily` 是日线兜底通道，被封期间这条兜底失效。

根因有三条，护栏逐条对应：

1. **把登录当轻操作** → 每个进程最多登录 `max_logins` 次（默认 2），
   超出视为设计缺陷直接抛错，而不是继续压服务端；
2. **没有频率控制** → 两次登录之间强制至少 `min_interval_s` 秒；
3. **被拉黑后还继续重试** → 识别 `10001011` 立即抛 `DataProviderBanned`，
   让调用方**停止整个任务**（每次失败登录都可能延长封禁）。

## 用法

    from aiq.data.rate_guard import guarded_login

    ok = guarded_login()          # 每进程最多 2 次，间隔 ≥2s
    if not ok:
        return                   # 拿不到会话就放弃，不要循环重试

    # 或作为上下文
    with session_guard() as ok:
        if ok:
            ...
"""
from __future__ import annotations

import logging
import time

logger = logging.getLogger(__name__)

#: 被拉黑的错误码（baostock）
BANNED_CODE = "10001011"

_state = {"logins": 0, "last_ts": 0.0, "banned": False}


class DataProviderBanned(RuntimeError):
    """数据源已把本机拉黑——必须停止任务，不要再重试。"""


def guarded_login(min_interval_s: float = 2.0, max_logins: int = 12) -> bool:
    """带频率与次数限制的 baostock 登录。

    被拉黑时抛 `DataProviderBanned`（**不要捕获后继续重试**）。
    超过 `max_logins` 时返回 False 并记 warning——调用方通常把登录放进了循环。

    2026-10-25 修：默认上限 2 → 12。原值把"长批量任务里会话被服务端断开后
    正常重连"也判成了循环 bug——实测服务器上 8 个并发 worker 被 baostock 断连
    （Broken pipe / 10002007）后，护栏直接拒绝重登，把可恢复的网络抖动放大成
    整批 5,202 只全部失败。真循环 bug 的表现是**每次取数都重登**（数千次），
    12 次仍能拦住；同时保留"封禁码立即抛错"这一最关键的刹车。
    """
    import baostock as bs

    if _state["banned"]:
        raise DataProviderBanned("baostock 已拉黑本机（此前已检测到），停止访问")

    if _state["logins"] >= max_logins:
        logger.warning(
            "baostock 登录次数已达上限 %d（本进程）——检查是否把 login 放在循环里",
            max_logins)
        return False

    wait = min_interval_s - (time.time() - _state["last_ts"])
    if wait > 0:
        time.sleep(wait)

    try:
        lg = bs.login()
    except Exception as e:  # noqa: BLE001
        logger.warning("baostock 登录异常: %s", e)
        return False
    _state["logins"] += 1
    _state["last_ts"] = time.time()

    if lg.error_code == BANNED_CODE:
        _state["banned"] = True
        raise DataProviderBanned(
            f"baostock 拉黑本机（{lg.error_code} {lg.error_msg}）——"
            "立即停止任务；频繁重试会延长封禁")
    if lg.error_code != "0":
        logger.warning("baostock 登录失败: %s %s", lg.error_code, lg.error_msg)
        return False
    return True


class session_guard:
    """上下文形式：进入时登录一次，退出时尽力登出。"""

    def __init__(self, **kw):
        self.kw = kw
        self.ok = False

    def __enter__(self) -> bool:
        self.ok = guarded_login(**self.kw)
        return self.ok

    def __exit__(self, *exc) -> None:
        if self.ok:
            try:
                import baostock as bs
                bs.logout()
            except Exception:  # noqa: BLE001
                pass
        return None


def reset_guard() -> None:
    """测试用：重置计数与封禁状态。"""
    _state.update({"logins": 0, "last_ts": 0.0, "banned": False})
