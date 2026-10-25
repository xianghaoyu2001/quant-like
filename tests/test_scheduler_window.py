"""P2-20 回归锁：调度器触发窗口必须允许补跑，且错失要告警。

旧实现 `match()` 要求 `now.hour==hh and now.minute==mm`，tick 间隔 20 秒、
`_fired` 按日去重且无补跑 → 只要目标那一分钟没跑到就永久静默丢弃。
"""

from __future__ import annotations

from datetime import datetime

from aiq.scheduler.simple import match, missed, should_fire

# 2026-10-26 是周一
MON = datetime(2026, 10, 26)


def _at(h, m, s=0, day=MON):
    return day.replace(hour=h, minute=m, second=s)


def test_exact_minute_still_fires():
    assert should_fire(_at(9, 35), "09:35") is True
    assert match(_at(9, 35), "09:35") is True


def test_within_grace_fires():
    """主循环晚到几分钟仍必须执行（旧实现会永久丢失）。"""
    assert should_fire(_at(9, 40), "09:35") is True
    assert should_fire(_at(9, 49, 59), "09:35") is True


def test_beyond_grace_does_not_fire():
    assert should_fire(_at(9, 51), "09:35") is False


def test_before_target_does_not_fire():
    assert should_fire(_at(9, 30), "09:35") is False


def test_weekend_does_not_fire():
    sat = datetime(2026, 10, 24)
    assert should_fire(_at(9, 35, day=sat), "09:35") is False
    assert missed(_at(9, 35, day=sat), "09:35") is False


def test_missed_detection():
    """超出宽限才叫"错过"（用于告警），且宽限内不算。"""
    assert missed(_at(9, 40), "09:35") is False
    assert missed(_at(10, 30), "09:35") is True


def test_weekday_spec():
    assert should_fire(_at(20, 0), "sun 20:00") is False     # 周一的 20:00 不是周日
    sun = datetime(2026, 10, 25)
    assert should_fire(_at(20, 0, day=sun), "sun 20:00") is True
