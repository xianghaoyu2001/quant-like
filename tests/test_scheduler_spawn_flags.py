"""回归锁（2026-10-30 用户反馈）：调度器子进程必须 CREATE_NO_WINDOW，
否则每个周期/日更都会闪出 cmd 窗口。"""
import os
import subprocess as sp
from aiq.scheduler.simple import _spawn_cli_subprocess


def test_spawn_uses_create_no_window(monkeypatch):
    calls = {}
    def fake_popen(*a, **k):
        calls.update(k)
        return None
    monkeypatch.setattr(sp, "Popen", fake_popen)
    _spawn_cli_subprocess("status")
    if os.name == "nt":
        assert calls.get("creationflags") == getattr(sp, "CREATE_NO_WINDOW", 0x08000000)
    else:
        assert calls.get("creationflags") == 0
