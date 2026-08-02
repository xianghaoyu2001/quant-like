"""网络健壮性：DNS 挂死隔离 + 全局 socket 兜底。

requests/httpx 的 timeout 不覆盖 DNS 解析(getaddrinfo)；本网络经 Clash 的
解析偶发挂死会让整条周期卡住（无 socket、无 CPU、永不返回）。这里提供：
- set_network_guard(): 全局 socket connect/read 兜底超时
- run_with_deadline(): 在 daemon 线程执行并限时放弃（线程隔离，挂死不影响主流程）
"""

from __future__ import annotations

import logging
import socket
import threading
from typing import Any, Callable

logger = logging.getLogger(__name__)


def set_network_guard(timeout_s: float = 20.0) -> None:
    """进程级：所有新建 socket 的 connect/read 超过 timeout_s 即抛超时。"""
    socket.setdefaulttimeout(timeout_s)


def run_with_deadline(fn: Callable[[], Any], timeout_s: float,
                      default: Any = None, desc: str = "网络调用") -> Any:
    """在独立 daemon 线程执行 fn，超过 deadline 放弃等待并返回 default。

    DNS 挂死无超时机制，只能隔离：主流程按 deadline 继续，挂死的线程
    由 daemon 线程在进程退出时回收。调用方原有的 try/except 语义保留：
    线程内异常会原样抛出。
    """
    result: dict[str, Any] = {}

    def _wrapped() -> None:
        try:
            result["value"] = fn()
        except BaseException as e:  # noqa: BLE001
            result["error"] = e

    t = threading.Thread(target=_wrapped, name=f"netdl-{desc[:12]}", daemon=True)
    t.start()
    t.join(timeout=timeout_s)
    if t.is_alive():
        logger.warning("%s 超时(%.0fs)，放弃等待（DNS/连接挂死已隔离）", desc, timeout_s)
        return default
    if "error" in result:
        raise result["error"]
    return result.get("value")
