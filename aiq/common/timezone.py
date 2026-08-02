"""统一时区：Asia/Shanghai。全项目禁止使用本地 naive 时间。"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Shanghai")


def now() -> datetime:
    return datetime.now(TZ)


def to_tz(dt) -> datetime:
    """把 naive 或其它时区的 datetime 归一到 Asia/Shanghai。"""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=TZ)
    return dt.astimezone(TZ)
