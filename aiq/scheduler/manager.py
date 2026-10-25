"""调度器进程管理（供面板控制台调用）：启动/停止/状态/日志。"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

import os
import subprocess
import sys
from pathlib import Path


def aiq_command() -> list[str]:
    """aiq 可执行命令（**唯一实现**，面板/调度器/守护共用）。

    优先级：AIQ_BIN 环境变量 > 同目录/上级目录 aiq.exe > 当前解释器 `-m aiq.cli`。

    P1-1（2026-10-25 审查，已复核·证实）：旧实现的最后一级回退
    `[sys.executable, "-m", "aiq.cli"]` 在**面板进程内是错的**——冻结版
    sys.executable 是 aiq-dashboard.exe，而 launcher.py 会无条件改写 sys.argv，
    于是面板上的"启动调度器"实际又拉起了一个面板进程（列表/按钮假成功）。
    另外面板 exe 在 panel/ 子目录、aiq.exe 在上一级，只查 `parent` 必然落空。
    """
    import os

    env_bin = os.environ.get("AIQ_BIN")
    if env_bin:
        cand = Path(env_bin)
        if cand.exists():
            return [str(cand)]
        logger.warning("AIQ_BIN=%s 不存在，回退自动探测", env_bin)
    if getattr(sys, "frozen", False):
        here = Path(sys.executable).parent
        for cand in (here / "aiq.exe", here.parent / "aiq.exe"):
            if cand.exists():
                return [str(cand)]
        raise RuntimeError(
            "找不到 aiq.exe：AIQ_BIN 未设置，且 panel/ 与上级目录均无 aiq.exe。"
            "请在启动脚本里设置 AIQ_BIN 指向 aiq.exe（面板会把这个错误显示出来）")
    exe = Path(__file__).resolve().parent.parent.parent / "aiq.exe"
    if exe.exists():
        return [str(exe)]
    return [sys.executable, "-m", "aiq.cli"]


def pid_file(data_dir: str | Path) -> Path:
    return Path(data_dir) / "scheduler.pid"


def scheduler_log_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / "logs" / "scheduler.log"


def pid_alive(pid: int) -> bool:
    """进程存活检查。Windows 上 os.kill(pid, 0) 会把 0 当 CTRL_C_EVENT 发给
    同控制台进程组（对自己调用直接 KeyboardInterrupt），必须用 OpenProcess。"""
    if os.name == "nt":
        import ctypes
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not h:
            return False
        ctypes.windll.kernel32.CloseHandle(h)
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def start_scheduler(data_dir: str | Path) -> int:
    """启动调度器（后台，日志写文件）。返回 PID；已运行则返回现有 PID。"""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    pf = pid_file(data_dir)
    if pf.exists():
        pid = int(pf.read_text().strip())
        if pid_alive(pid):
            return pid
        pf.unlink(missing_ok=True)
    log = scheduler_log_path(data_dir)
    log.parent.mkdir(parents=True, exist_ok=True)
    f = open(log, "a", encoding="utf-8")
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen([*aiq_command(), "run"], stdout=f, stderr=f,
                            stdin=subprocess.DEVNULL, creationflags=flags)
    pf.write_text(str(proc.pid))
    return proc.pid


def stop_scheduler(data_dir: str | Path) -> bool:
    """停止调度器（含子进程）。返回是否找到了进程。"""
    pf = pid_file(data_dir)
    if not pf.exists():
        return False
    pid = int(pf.read_text().strip())
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                           capture_output=True, timeout=20)
        else:
            os.kill(pid, 15)
    except Exception:  # noqa: BLE001
        pass
    pf.unlink(missing_ok=True)
    return True


def scheduler_status(data_dir: str | Path) -> str:
    pf = pid_file(data_dir)
    if pf.exists():
        pid = int(pf.read_text().strip())
        if pid_alive(pid):
            return "运行中"
    return "未运行"


def scheduler_log_tail(data_dir: str | Path, n: int = 15) -> str:
    # P（2026-08-07）：SimpleScheduler 起日志走 logging → logs/aiq.log，
    # scheduler.log 停更在旧 APScheduler 时代——面板"调度器运行日志"曾
    # 永远显示旧内容（用户反馈"卡到三号"）。优先新日志，回退旧文件。
    def _tail(path: Path) -> str | None:
        if not path.exists():
            return None
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("gbk", errors="replace")
        lines = text.splitlines()
        return "\n".join(lines[-n:])

    aiq_log = Path(data_dir) / "logs" / "aiq.log"
    tail = _tail(aiq_log)
    if tail:
        return tail
    return _tail(scheduler_log_path(data_dir)) or ""
