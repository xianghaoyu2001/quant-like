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
import warnings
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
# 上次自检结果（用于"恢复通知"：上次失败、本次通过时补发一封恢复邮件）
_STATE = PORTABLE / "data" / "logs" / "premarket_last.json"


def _now_str() -> str:
    try:
        from aiq.common.timezone import now as _tz_now
        return _tz_now().strftime("%Y-%m-%d %H:%M:%S")
    except Exception:  # noqa: BLE001
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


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


def _active_model_rows() -> list[dict]:
    """现役（lgb、regime 为空、未退役）注册表行，path 已按运行链路解析。"""
    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore
    from aiq.ml.registry import resolve_model_path
    cfg = load_config()
    data_dir = str(cfg["paths"]["data_dir"])
    s = SqliteStore(Path(data_dir) / cfg["paths"]["db_file"])
    rows = list(s.query(
        "SELECT model_version, path, trained_at FROM model_registry "
        "WHERE kind='lgb' AND regime IS NULL "
        "AND (status IS NULL OR status!='retired')"))
    out = []
    for r in rows:
        d = dict(r)
        d["resolved"] = resolve_model_path(r["path"], data_dir)
        out.append(d)
    out.sort(key=lambda x: str(x.get("trained_at") or ""), reverse=True)
    return out


def c_models():
    """现役模型：文件存在 + 能 joblib 加载 + 最新模型契约与当前代码一致。

    2026-10-28 假告警根因：注册表里可能存在**相对路径**（训练进程 cwd=data_dir
    时写入 "models/xxx.joblib"），而整条运行链路统一用
    registry.resolve_model_path(path, data_dir) 解析；本检查旧实现直接
    Path(path).exists() → 从别的 CWD 跑就判成缺失、每天发假告警。
    现在：① 与运行链路同一解析；② 从"文件存在"升级为"能加载 + 契约匹配"；
    ③ detail 带最近模型版本/训练时间/特征数，一眼看出昨晚是否换了模型。
    """
    import joblib
    from aiq.features.pipeline import FEATURE_CONTRACT_VERSION

    rows = _active_model_rows()
    if not rows:
        return False, "注册表无 active 模型"

    missing, broken = [], []
    for r in rows:
        p = r.get("resolved")
        if not p or not Path(str(p)).exists():
            missing.append(str(r["model_version"]))
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                art = joblib.load(str(p))
            if not isinstance(art, dict) or "model" not in art:
                broken.append(f"{r['model_version']}(结构异常)")
        except Exception as e:  # noqa: BLE001
            broken.append(f"{r['model_version']}({type(e).__name__})")

    newest = rows[0]
    newest_meta = ""
    contract_bad = None
    if str(newest["model_version"]) not in missing:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                art = joblib.load(str(newest["resolved"]))
            n_feat = len(art.get("cols") or [])
            cv = str(art.get("feature_contract_version") or "?")
            newest_meta = (f"最新={newest['model_version']}"
                           f"（{str(newest.get('trained_at') or '')[:19]}，"
                           f"{n_feat} 特征，契约 {cv}）")
            if cv not in ("?", str(FEATURE_CONTRACT_VERSION)):
                contract_bad = (f"最新模型契约 {cv} != 当前代码 "
                                f"{FEATURE_CONTRACT_VERSION} → 预测列集不一致，"
                                "需重训或回滚模型")
        except Exception:  # noqa: BLE001
            newest_meta = f"最新={newest['model_version']}（元信息读取失败）"

    problems = []
    if missing:
        problems.append(f"缺失文件 {len(missing)}（{','.join(missing)}）")
    if broken:
        problems.append(f"无法加载 {len(broken)}（{','.join(broken)}）")
    if contract_bad:
        problems.append(contract_bad)
    detail = f"{len(rows)} 个 active 模型" + (f"，{newest_meta}" if newest_meta else "")
    if problems:
        detail += "；" + "；".join(problems)
    return not problems, detail


def c_mail():
    import os
    need = ("MAIL_SMTP_HOST", "MAIL_USER", "MAIL_PASS", "MAIL_TO")
    envf = PORTABLE / ".env"
    txt = envf.read_text(encoding="utf-8") if envf.exists() else ""
    miss = [k for k in need if f"{k}=" not in txt and not os.environ.get(k)]
    return not miss, f"缺失 {miss}" if miss else "SMTP 配置齐全"


_SUGGEST = {
    "调度器进程": "运行 E:/aiq-portable/start_all.cmd 拉起调度器；若反复失败看"
                  "data/logs/scheduler_console_err.log。",
    "交易日历": "检查 data/trade_calendar.json 是否含今天；换年或调休后需重新生成。",
    "Liveness 任务": "在任务计划程序里启用 AIQ_Liveness（schtasks /change /tn AIQ_Liveness /enable）。",
    "行情数据": "跑一轮 aiq fetch 补数据；若数据源限流，等 30 分钟重试（参考 AIQ_FetchRetry）。",
    "现役模型": "缺失→用 scripts/verify_deployment.py 复核并恢复模型；无法加载→文件损坏，"
                "回滚 _backup 或重新部署；契约不一致→用当前代码重训，或把上一个模型置回 active。",
    "邮件配置": "检查 E:/aiq-portable/.env 的 MAIL_SMTP_HOST / MAIL_USER / MAIL_PASS / MAIL_TO。",
}


def _env_snapshot() -> list[str]:
    """环境快照：出问题时一眼看清哪一版代码、数据、模型在跑。"""
    out = []
    try:
        exe = PORTABLE / "aiq.exe"
        if exe.exists():
            import hashlib
            h = hashlib.sha256(exe.read_bytes()).hexdigest()[:10]
            mtime = datetime.fromtimestamp(exe.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            out.append(f"生产 exe: {h}（构建于 {mtime}）")
    except Exception:  # noqa: BLE001
        pass
    try:
        from aiq.data.sqlite_store import SqliteStore
        s = SqliteStore(PORTABLE / "data" / "aiq.db")
        mx = (s.query_one("SELECT MAX(trade_date) mx FROM daily_bar WHERE data_version='v1'")
              or {}).get("mx")
        out.append(f"行情末日: {mx}")
    except Exception:  # noqa: BLE001
        pass
    try:
        rows = _active_model_rows()
        if rows:
            newest = rows[0]
            out.append(f"在役最新模型: {newest['model_version']}"
                       f"（{str(newest.get('trained_at') or '')[:19]}）")
            out.append(f"active 模型数: {len(rows)}")
    except Exception:  # noqa: BLE001
        pass
    return out


def _render(results, failed: bool) -> str:
    """邮件正文：结论 + 失败项 + 处置建议 + 通过项 + 环境快照。"""
    body = ["以下检查未通过，请立即处理：" if failed else "上次未通过的项目已全部恢复：", ""]
    for name, ok, detail in results:
        body.append(f"{'✓' if ok else '✗'} {name}: {detail}")
    if failed:
        body += ["", "—— 处置建议 ——"]
        for name, ok, detail in results:
            if not ok and name in _SUGGEST:
                body.append(f"· {name}: {_SUGGEST[name]}")
    passed = [n for n, ok, _ in results if ok]
    if passed:
        body += ["", "—— 通过项 ——", "、".join(passed)]
    snap = _env_snapshot()
    if snap:
        body += ["", "—— 环境快照 ——"] + snap
    body += ["", f"生成时间: {_now_str()}",
             "（本邮件由 E:/aiq-portable/premarket_check.bat 自动发送）"]
    return "\n".join(body)


def _load_state() -> dict:
    try:
        return json.loads(_STATE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _save_state(failed: bool) -> None:
    try:
        _STATE.parent.mkdir(parents=True, exist_ok=True)
        _STATE.write_text(json.dumps({"failed": failed, "time": _now_str()},
                                     ensure_ascii=False), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    no_mail = "--no-mail" in argv

    results = [check(n, f) for n, f in (
        ("调度器进程", c_scheduler), ("交易日历", c_calendar),
        ("Liveness 任务", c_liveness), ("行情数据", c_data_fresh),
        ("现役模型", c_models), ("邮件配置", c_mail))]
    bad = [r for r in results if not r[1]]
    for name, ok, detail in results:
        print(f"{'✓' if ok else '✗'} {name}: {detail}")
    snap = _env_snapshot()
    if snap:
        print("— 环境快照 —")
        for s in snap:
            print("  " + s)

    prev = _load_state()
    body = _render(results, failed=bool(bad))
    recover = bool(prev.get("failed")) and not bad

    if no_mail:
        print("\n[--no-mail] 不发送邮件，正文预览：\n" + "-" * 60)
        print(body)
        print("-" * 60)
        return 1 if bad else 0

    if bad:
        try:
            from aiq.notify.email_channel import send_email
            send_email("【AIQ 告警】开盘前自检失败", body)
            print("\n已发告警邮件")
        except Exception as e:  # noqa: BLE001
            print(f"\n告警邮件发送失败: {e}")
        _save_state(True)
        return 1
    if recover:
        try:
            from aiq.notify.email_channel import send_email
            send_email("【AIQ 恢复】开盘前自检已通过", body)
            print("\n已发恢复邮件")
        except Exception as e:  # noqa: BLE001
            print(f"\n恢复邮件发送失败: {e}")
    _save_state(False)
    print("\n全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
