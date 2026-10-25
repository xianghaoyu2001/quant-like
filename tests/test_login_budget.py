"""登录预算的回归锁（2026-10-25 封禁事故）。

事故：同一 IP 在 26 分钟内登录 3 次（会话退化后反复重启），加上当天多次探测，
累计约 20 次登录 → 进黑名单。`rate_guard` 的进程内计数拦不住"重启"这种模式，
所以必须有落盘的跨进程预算。
"""

from __future__ import annotations

import pytest

from aiq.data import login_budget as lb


def test_consume_until_hour_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(lb, "MAX_PER_HOUR", 3)
    monkeypatch.setattr(lb, "MAX_PER_DAY", 100)
    for _ in range(3):
        lb.consume_login(tmp_path)
    assert lb.budget_status(tmp_path)["hour"] == 3
    with pytest.raises(lb.LoginBudgetExceeded) as ei:
        lb.consume_login(tmp_path)
    assert "1 小时内" in str(ei.value)


def test_day_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(lb, "MAX_PER_HOUR", 100)
    monkeypatch.setattr(lb, "MAX_PER_DAY", 2)
    lb.consume_login(tmp_path)
    lb.consume_login(tmp_path)
    with pytest.raises(lb.LoginBudgetExceeded):
        lb.consume_login(tmp_path)


def test_budget_persists_across_processes(tmp_path, monkeypatch):
    """关键：**新进程也要看到旧计数**（进程内计数拦不住重启循环）。"""
    monkeypatch.setattr(lb, "MAX_PER_HOUR", 2)
    monkeypatch.setattr(lb, "MAX_PER_DAY", 100)
    lb.consume_login(tmp_path)
    lb.consume_login(tmp_path)
    # 模拟进程重启：重新 import 出来的状态必须还在（因为落在文件里）
    import importlib
    importlib.reload(lb)
    monkeypatch.setattr(lb, "MAX_PER_HOUR", 2)
    with pytest.raises(lb.LoginBudgetExceeded):
        lb.consume_login(tmp_path)


def test_old_stamps_expire(tmp_path, monkeypatch):
    monkeypatch.setattr(lb, "MAX_PER_HOUR", 2)
    monkeypatch.setattr(lb, "MAX_PER_DAY", 100)
    p = lb._path(tmp_path)
    p.write_text("[0.0, 0.0]", encoding="utf-8")     # 1970 年的登录
    lb.consume_login(tmp_path)                      # 不应因过期记录被拦
    assert lb.budget_status(tmp_path)["hour"] == 1
