# -*- coding: utf-8 -*-
"""系统存活看门狗 —— 解决"静默死亡"（2026-10-23 用户反馈"最近没收到邮件"）。

## 为什么需要它

2026-09-30 系统 OOM 停机，一直到 10-23 01:06 才人工拉起。这 3 周里：
- `push_log` 没有任何记录（因为没有任何推送）；
- 用户以为"邮件坏了"，实际是**整个进程死了**；
- 进程内部的任何告警都发不出来——**只有进程外的检查才能发现进程死了**。

所以本脚本必须由 **Windows 计划任务**（进程外）定时调用，不能挂在调度器自己身上。

## 检查项

1. 调度器进程存在（`aiq.cli run`）
2. 交易日盘中，最近一次成功周期不超过 `--max-cycle-age` 分钟（默认 90）
3. 最近 24h 内有过成功推送（email 或 weixin 任一 `status=ok`）

任一项不满足 → 发邮件告警（同一故障 90 分钟内不重复发，避免刷屏）。

## 用法

    python scripts/watchdog.py            # 检查并在异常时告警
    python scripts/watchdog.py --dry-run  # 只打印结论，不发邮件

退出码：0=健康（或非交易时段跳过）；1=发现异常并已告警。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

STATE_NAME = "watchdog_state.json"
ALERT_COOLDOWN_MIN = 90


#: 调度器进程命令行匹配（两种启动形式都必须认出来，否则会误报"进程不存在"）：
#:   - 模块形式：``python -m aiq.cli run``      → "aiq.cli run"
#:   - 脚本形式：``python ...\aiq\cli.py run``  → "aiq\cli.py run"
SCHED_PATTERN = r"aiq\.cli run|aiq[\\/]cli\.py run"


def _find_scheduler() -> list[str]:
    r"""用 CIM 查调度器进程（Windows）。返回 pid 列表。

    ⚠️ 2026-10-24 实测误报事故：原实现只匹配 `aiq\.cli run`（``-m aiq.cli run``
    的模块形式）。但调度器也可能以**脚本路径形式**启动
    （``python.exe E:\ai-quant\aiq\cli.py run``），此时正则不匹配 →
    看门狗在调度器**正常运行**的情况下报"调度器进程不存在"并发出告警邮件。

    现在同时接受两种形式：
      - ``-m aiq.cli run``      → "aiq.cli run"
      - ``...\aiq\cli.py run`` → "aiq\cli.py run" / "aiq/cli.py run"
    """
    pattern = SCHED_PATTERN
    # 2026-10-25：调度器现在有两种运行形态，**都必须认**：
    #   ① 源码模式： python.exe -m aiq.cli run / python.exe ...\aiq\cli.py run
    #   ② 打包模式： aiq.exe run   ← 用户要求日常使用打包版后成为默认形态
    # 只认 ① 会让看门狗在打包版正常运行时误报"进程不存在"（实测过）。
    _ps = (
        "$o=@();"
        "$o+=Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
        f"Where-Object {{ $_.CommandLine -match '{pattern}' }};"
        "$o+=Get-CimInstance Win32_Process -Filter \"Name='aiq.exe'\" | "
        "Where-Object { $_.CommandLine -match '\\brun\\b' };"
        "$o | ForEach-Object { $_.ProcessId }"
    )
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", _ps],
            capture_output=True, text=True, timeout=30,
            # 2026-10-24 用户反馈"一直在弹终端"：看门狗每 30 分钟跑一次，
            # 每次 subprocess 起 powershell 都会闪一个黑框。CREATE_NO_WINDOW
            # 才是真正的无窗口启动（-WindowStyle Hidden 对控制台程序不够）。
            creationflags=(0x08000000 if sys.platform == "win32" else 0))
        return [ln.strip() for ln in out.stdout.splitlines() if ln.strip().isdigit()]
    except Exception:  # noqa: BLE001
        return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-cycle-age", type=int, default=90,
                    help="盘中最近成功周期允许的最大间隔（分钟）")
    args = ap.parse_args()

    from aiq.common.calendar import is_trade_date
    from aiq.common.timezone import now as tz_now
    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore

    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    now = tz_now()
    today = now.strftime("%Y-%m-%d")
    problems: list[str] = []

    # 1) 调度器进程
    pids = _find_scheduler()
    if not pids:
        problems.append("调度器进程不存在（未见 `aiq.cli run`）")
    # 2) 盘中周期新鲜度
    in_session = is_trade_date(today) and (9, 30) <= (now.hour, now.minute) <= (15, 5)
    if in_session:
        row = store.query_one(
            "SELECT MAX(ts) mx FROM cycle_log WHERE status='ok' AND ts>=?",
            (f"{today} 00:00:00",))
        mx = row["mx"] if row else None
        if not mx:
            problems.append(f"今日尚无成功周期（{today}）")
        else:
            try:
                last = datetime.fromisoformat(str(mx))
                age = (now.replace(tzinfo=None) - last.replace(tzinfo=None)).total_seconds() / 60
                if age > args.max_cycle_age:
                    problems.append(f"最近成功周期已过去 {age:.0f} 分钟"
                                    f"（>{args.max_cycle_age}，最后 {mx}）")
            except Exception:  # noqa: BLE001
                pass
    # 3) 交易日 24h 内是否有过成功推送（非交易日不判——否则周末必误报）
    if is_trade_date(today):
        since = (now - timedelta(hours=24)).strftime("%Y-%m-%d %H:%M:%S")
        ok_push = store.query_one(
            "SELECT COUNT(*) c FROM push_log WHERE status='ok' AND ts>=?", (since,))
        if not ok_push or not ok_push["c"]:
            problems.append("最近 24 小时没有任何成功推送（email/weixin 均无 ok）")

    stamp = f"{today} {now.strftime('%H:%M')}"
    if not problems:
        print(f"[{stamp}] 健康：scheduler pids={pids}，盘中={in_session}")
        return 0

    msg = "\n".join(f"  · {p}" for p in problems)
    print(f"[{stamp}] 异常：\n{msg}")

    # 告警冷却（避免每 30 分钟刷一次）
    state_path = Path(cfg["paths"]["data_dir"]) / STATE_NAME
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        state = {}
    last = state.get("last_alert_at")
    if last:
        try:
            delta = (now.replace(tzinfo=None)
                     - datetime.fromisoformat(last).replace(tzinfo=None)).total_seconds() / 60
            if delta < ALERT_COOLDOWN_MIN:
                print(f"  冷却中（上次告警 {delta:.0f} 分钟前 < {ALERT_COOLDOWN_MIN}），本次不重发")
                return 1
        except Exception:  # noqa: BLE001
            pass

    if args.dry_run:
        print("  [dry-run] 不发送邮件")
        return 1

    from aiq.notify.email_channel import send_email
    text = (f"AI量化系统自检发现异常（{stamp}）：\n\n{msg}\n\n"
            f"调度器 pids: {pids or '无'}\n"
            f"处理：检查 E:\\aiq-portable\\data\\logs\\aiq.log 尾部，"
            f"必要时重启 start_source.ps1。\n")
    ok, detail = send_email("【告警】AI量化系统异常", text)
    print(f"  告警邮件: ok={ok} {detail}")
    if ok:
        state["last_alert_at"] = now.isoformat()
        state["last_problems"] = problems
        state_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    return 1


if __name__ == "__main__":
    sys.exit(main())
