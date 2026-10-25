"""登录预算：把"登录次数"变成跨进程的硬约束（P2-2 的补充，2026-10-25 封禁事故后）。

## 为什么要文件级计数

`rate_guard` 原有的 `max_logins` 是**进程内**计数——进程一重启就归零。
而 2026-10-25 的封禁正是"反复重启"造成的：同一 IP 在 26 分钟内登录 3 次，
加上当天的多次探测，累计约 20 次登录 → 触发黑名单（罚期 = 本年累计次数 × 6 小时）。

**进程内计数拦不住这种模式**，必须落盘。

## 规则

- 任意 1 小时内最多 `MAX_PER_HOUR` 次登录
- 任意 24 小时内最多 `MAX_PER_DAY` 次登录
- 超限直接抛 `LoginBudgetExceeded`，**不发起登录**（避免把罚期继续拉长）
- 计数文件默认 `data/.login_budget.json`（原子写）

用法：
    from aiq.data.login_budget import consume_login, budget_status
    consume_login(data_dir)        # 超限抛异常；成功则 +1
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

MAX_PER_HOUR = 6
MAX_PER_DAY = 20
_HOUR = 3600.0
_DAY = 86400.0


class LoginBudgetExceeded(RuntimeError):
    """登录预算用尽——**不要再试**，等窗口滑过或排查是否有重启循环。"""


def _path(data_dir: str | Path) -> Path:
    return Path(data_dir) / ".login_budget.json"


def _load(p: Path) -> list[float]:
    if not p.exists():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return [float(x) for x in raw if isinstance(x, (int, float))]
    except Exception:  # noqa: BLE001
        return []


def _save(p: Path, stamps: list[float]) -> None:
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(sorted(stamps)), encoding="utf-8")
    os.replace(tmp, p)          # 原子替换，避免半写坏文件


def budget_status(data_dir: str | Path) -> dict:
    """返回当前窗口内的登录次数（不消费）。"""
    now = time.time()
    stamps = _load(_path(data_dir))
    hour = [t for t in stamps if now - t < _HOUR]
    day = [t for t in stamps if now - t < _DAY]
    return {"hour": len(hour), "day": len(day),
            "max_hour": MAX_PER_HOUR, "max_day": MAX_PER_DAY}


def consume_login(data_dir: str | Path) -> None:
    """记一次登录；超预算抛 LoginBudgetExceeded（**不写入计数、不发起登录**）。"""
    p = _path(data_dir)
    now = time.time()
    stamps = [t for t in _load(p) if now - t < _DAY]     # 顺手清理过期
    hour = [t for t in stamps if now - t < _HOUR]
    if len(hour) >= MAX_PER_HOUR:
        raise LoginBudgetExceeded(
            f"1 小时内已登录 {len(hour)} 次（上限 {MAX_PER_HOUR}）——"
            "2026-10-25 就是因为短时间内反复重启导致 IP 被封（罚期=本年累计次数×6h）。"
            "请等待窗口滑过，并检查是否有重启循环在刷登录")
    if len(stamps) >= MAX_PER_DAY:
        raise LoginBudgetExceeded(
            f"24 小时内已登录 {len(stamps)} 次（上限 {MAX_PER_DAY}）——"
            "今天的配额已用完，明天再跑")
    stamps.append(now)
    _save(p, stamps)
