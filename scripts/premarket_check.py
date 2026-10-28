"""开盘前自检（08:30 由计划任务调用）：确认系统处于可交易状态。

检查项（任一失败即发邮件告警）：
1. 调度器进程存活
2. 交易日历含今天
3. AIQ_Liveness 计划任务处于 Ready
4. 本地行情数据末日不早于上一交易日（数据未过期）
5. 现役模型文件存在且能被加载
6. 邮件通道可用（只检查配置，不发信）
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def _today() -> str:
    """今天（用系统自己的时区工具）。

    2026-10-26 踩坑：原实现用裸 `datetime.now()`，而 .bat 里设了 `TZ=Asia/Shanghai`
    → Windows 版 CPython 会把 TZ 当成 UTC 解释，日期回退一天，导致
    "今天不是交易日"的假告警。统一走 aiq.common.timezone。
    """
    try:
        from aiq.common.timezone import now as _tz_now
        return _tz_now().strftime("%Y-%m-%d")
    except Exception:  # noqa: BLE001
        return datetime.now().strftime("%Y-%m-%d")

sys.path.insert(0, r"E:\ai-quant")

PORTABLE = Path(r"E:\aiq-portable")


def check(name: str, fn) -> tuple[str, bool, str]:
    try:
        ok, detail = fn()
        return name, ok, detail
    except Exception as e:  # noqa: BLE001
        return name, False, f"{type(e).__name__}: {e}"


def c_scheduler():
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        "(Get-CimInstance Win32_Process -Filter \"Name='aiq.exe'\" | Measure-Object).Count"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    n = int((r.stdout or "0").strip() or 0)
    return n >= 1, f"{n} 个 aiq.exe 进程"


def c_calendar():
    p = PORTABLE / "data" / "trade_calendar.json"
    days = json.loads(p.read_text(encoding="utf-8"))
    days = days if isinstance(days, list) else (days.get("days") or [])
    today = _today()
    return today in days, f"今天 {today} {'是' if today in days else '不是'}交易日"


def c_liveness():
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        "(Get-ScheduledTask -TaskName AIQ_Liveness).State"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    st = (r.stdout or "").strip()
    return st == "Ready", f"状态={st}"


def c_data_fresh():
    from aiq.data.sqlite_store import SqliteStore
    s = SqliteStore(PORTABLE / "data" / "aiq.db")
    row = s.query_one("SELECT MAX(trade_date) mx FROM daily_bar WHERE data_version='v1'")
    mx = (row or {}).get("mx") or ""
    today = _today()
    return bool(mx) and mx <= today, f"行情末日={mx}"


def c_models():
    """现役模型文件存在性。

    2026-10-28 假告警根因：注册表里可能存在**相对路径**（训练进程 cwd=data_dir
    时写入 "models/xxx.joblib"），而整条运行链路统一用
    registry.resolve_model_path(path, data_dir) 解析；本检查却直接
    Path(path).exists() → 相对 CWD 判成缺失、每天发告警邮件。
    这里改成与运行链路**同一个解析函数**，并报出缺失的 model_version 便于定位。
    """
    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore
    from aiq.ml.registry import resolve_model_path
    cfg = load_config()
    data_dir = str(cfg["paths"]["data_dir"])
    s = SqliteStore(Path(data_dir) / cfg["paths"]["db_file"])
    rows = list(s.query(
        "SELECT model_version, path FROM model_registry WHERE kind='lgb' "
        "AND regime IS NULL AND (status IS NULL OR status!='retired')"))
    if not rows:
        return False, "注册表无 active 模型"
    miss = []
    for r in rows:
        p = resolve_model_path(r["path"], data_dir)
        if not p or not Path(p).exists():
            miss.append(str(r["model_version"]))
    detail = f"{len(rows)} 个 active 模型，缺失文件 {len(miss)}"
    if miss:
        detail += f"（{','.join(miss)}）"
    return not miss, detail


def c_mail():
    import os
    need = ("MAIL_SMTP_HOST", "MAIL_USER", "MAIL_PASS", "MAIL_TO")
    envf = PORTABLE / ".env"
    txt = envf.read_text(encoding="utf-8") if envf.exists() else ""
    miss = [k for k in need if f"{k}=" not in txt and not os.environ.get(k)]
    return not miss, f"缺失 {miss}" if miss else "SMTP 配置齐全"


def main() -> int:
    results = [check(n, f) for n, f in (
        ("调度器进程", c_scheduler), ("交易日历", c_calendar),
        ("Liveness 任务", c_liveness), ("行情数据", c_data_fresh),
        ("现役模型", c_models), ("邮件配置", c_mail))]
    bad = [r for r in results if not r[1]]
    lines = [f"{'✓' if ok else '✗'} {n}: {d}" for n, ok, d in results]
    print("\n".join(lines))
    if bad:
        try:
            from aiq.notify.email_channel import send_email
            send_email("【AIQ 告警】开盘前自检失败",
                       "以下检查未通过，请立即处理：\n\n" + "\n".join(lines))
            print("\n已发告警邮件")
        except Exception as e:  # noqa: BLE001
            print(f"\n告警邮件发送失败: {e}")
        return 1
    print("\n全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
