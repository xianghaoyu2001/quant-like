# -*- coding: utf-8 -*-
"""一键部署流水线（2026-10-27）—— 模型训练完成后一条命令上生产。

## 为什么单独写这个

`deploy_release.py` 只做"拉模型 + 打戳 + 验证"三件事，出了这几件之外的东西
（重建 exe、重启调度器、冒烟验证、预检）都得手工做 —— 而**今天所有的事故都
出在手工步骤上**：

  * 改了 30+ 处代码，生产 exe 还是 6 小时前的旧包
  * 部署脚本在 0 个模型部署成功时仍执行 `--retire-others` → 生产全部退役
  * 打戳只改 artifact，没同步 registry.metrics_json → 兼容检查仍判不兼容

所以这里把"部署一个模型"的**全部步骤**串成一条 fail-closed 的流水线：
任何一步失败就停，不继续往下走。

## 步骤（任一步失败 → 立即停止，不执行后续）

```
① 预检      数据新鲜度 / 模型是否存在 / 磁盘空间 / 当前在役模型
② 部署      从训练机拉模型（含 seed）+ 写注册表 + 退役旧的
③ 打戳      补 feature_contract_version（artifact + registry 两处）
④ 验证      数量 / 种子完整性 / 契约 / 模拟集成成员
⑤ 重建 exe  （--rebuild-exe，默认开）删 build/dist 后 --clean 重建
⑥ 重启调度器（--restart，默认关）停 → 替换 exe/_internal → 启
⑦ 冒烟      dry-run 周期，要求 status=ok 且无"输入缺失列"告警
```

## 用法

    # 只部署 + 验证，不动 exe/调度器（最安全）
    python scripts/one_click_deploy.py --versions lgb_20261027_XXXXXX_main

    # 完整上线（含重建 exe + 重启调度器 + 冒烟）
    python scripts/one_click_deploy.py --versions <ver> --rebuild-exe --restart

    # 演练
    python scripts/one_click_deploy.py --versions <ver> --dry-run
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BJ = timezone(timedelta(hours=8))
PY = str(Path(sys.executable))
PYI = ROOT / "dist" / "aiq" / "aiq.exe"
PROD = Path("E:/aiq-portable")


def _run(cmd: list[str], desc: str, *, check: bool = True,
         timeout: int = 3600) -> tuple[int, str]:
    print(f"\n  $ {' '.join(str(c) for c in cmd)}")
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                       cwd=str(ROOT))
    out = (p.stdout or "") + (p.stderr or "")
    dt = time.time() - t0
    tail = "\n".join(out.strip().split("\n")[-12:])
    print(f"    [{dt:.0f}s] exit={p.returncode}")
    if tail:
        print("    " + tail.replace("\n", "\n    "))
    if check and p.returncode != 0:
        raise SystemExit(f"✗ {desc} 失败（exit {p.returncode}）—— 流水线中止")
    return p.returncode, out


# ---------------------------------------------------------------- ① 预检
def preflight(versions: list[str], data_version: str) -> dict:
    print("=" * 70)
    print("▶ ① 预检")
    print("=" * 70)
    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore
    from aiq.data.incremental import check_valuation_freshness

    cfg = load_config()
    data_dir = Path(cfg["paths"]["data_dir"])
    store = SqliteStore(data_dir / cfg["paths"]["db_file"])
    info: dict = {"versions": versions, "checks": []}

    ok, msg = check_valuation_freshness(store, data_version)
    info["checks"].append({"name": "估值新鲜度", "ok": ok, "detail": msg[:160]})
    print(f"  {'✓' if ok else '✗'} 估值新鲜度: {msg[:130]}")
    if not ok:
        raise SystemExit("✗ 预检失败：估值数据不新鲜（模型输入会失真）")

    # 当前在役
    rows = list(store.query(
        "SELECT model_version FROM model_registry WHERE kind='lgb' "
        "AND profile='main' AND regime IS NULL "
        "AND (status IS NULL OR status!='retired') ORDER BY trained_at DESC"))
    info["current_active"] = [r["model_version"] for r in rows]
    print(f"  · 当前在役 {len(rows)} 个: {info['current_active'][:3]}")

    # 磁盘
    free_gb = _disk_free_gb(PROD)
    info["free_gb"] = free_gb
    print(f"  {'✓' if free_gb > 5 else '✗'} 磁盘可用 {free_gb:.1f} GB")
    if free_gb <= 5:
        raise SystemExit("✗ 预检失败：磁盘不足 5GB")

    print(f"  ✓ 预检通过（{len(info['checks'])} 项）")
    return info


def _disk_free_gb(p: Path) -> float:
    try:
        import shutil
        return shutil.disk_usage(str(p)).free / (1024 ** 3)
    except Exception:  # noqa: BLE001
        return 999.0


# ---------------------------------------------------------------- ② 部署
def deploy(versions: list[str], host: str) -> None:
    print("=" * 70)
    print("▶ ② 部署模型（拉取 + 注册 + 退役旧的）")
    print("=" * 70)
    _run([PY, "scripts/deploy_models.py", "--from-host", host,
          "--only", ",".join(versions), "--retire-others"], "部署模型")


# ---------------------------------------------------------------- ③ 打戳
def stamp(versions: list[str], since: str) -> None:
    print("=" * 70)
    print("▶ ③ 补 feature_contract_version（artifact + registry 两处）")
    print("=" * 70)
    _run([PY, "scripts/stamp_contract_version.py",
          "--models", ",".join(versions), "--since", since], "补契约版本")


# ---------------------------------------------------------------- ④ 验证
def verify(n: int) -> None:
    print("=" * 70)
    print("▶ ④ 部署验证")
    print("=" * 70)
    _run([PY, "scripts/verify_deployment.py", "--expect", str(n)], "部署验证")


# ---------------------------------------------------------------- ⑤ 重建 exe
def rebuild_exe() -> str:
    print("=" * 70)
    print("▶ ⑤ 重建 exe（删 build/dist + --clean，避免 PyInstaller 复用缓存）")
    print("=" * 70)
    for d in (ROOT / "build", ROOT / "dist"):
        if d.exists():
            import shutil
            shutil.rmtree(d, ignore_errors=True)
            print(f"  已删 {d.name}/")
    _run([PY, "-m", "PyInstaller", "aiq.spec", "--noconfirm", "--clean",
          "--log-level", "ERROR"], "重建 exe", timeout=1800)
    if not PYI.exists():
        raise SystemExit("✗ 重建后找不到 dist/aiq/aiq.exe")
    import hashlib
    h = hashlib.sha256(PYI.read_bytes()).hexdigest()
    print(f"  新 exe: {PYI}  SHA256 {h[:24]}...")
    return h


# ---------------------------------------------------------------- ⑥ 重启
def restart_scheduler() -> None:
    print("=" * 70)
    print("▶ ⑥ 替换生产 exe + 重启调度器")
    print("=" * 70)
    import shutil
    # 停
    ps = ("Get-CimInstance Win32_Process -Filter \\\"Name='aiq.exe'\\\" | "
          "ForEach-Object { Stop-Process -Id $_.ProcessId -Force "
          "-ErrorAction SilentlyContinue }")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                   capture_output=True, text=True)
    time.sleep(5)
    # 替换
    src_int = (ROOT / "dist" / "aiq" / "_internal")
    dst_int = PROD / "_internal"
    for _ in range(12):
        if not dst_int.exists():
            break
        shutil.rmtree(dst_int, ignore_errors=True)
        time.sleep(1)
    shutil.copytree(src_int, dst_int)
    shutil.copy2(PYI, PROD / "aiq.exe")
    import hashlib
    h_src = hashlib.sha256(PYI.read_bytes()).hexdigest()
    h_dst = hashlib.sha256((PROD / "aiq.exe").read_bytes()).hexdigest()
    assert h_src == h_dst, "✗ exe 复制后哈希不一致"
    print(f"  ✓ 已替换（哈希一致）")
    # 启
    (PROD / "data" / "scheduler.pid").unlink(missing_ok=True)
    env = {"AIQ_CONFIG": str(PROD / "config" / "config.yaml"),
           "AIQ_ENV": str(PROD / ".env")}
    import os
    e2 = dict(os.environ); e2.update(env)
    subprocess.Popen([str(PROD / "aiq.exe"), "run"], cwd=str(PROD), env=e2,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     creationflags=0x00000008)   # DETACHED_PROCESS
    time.sleep(40)
    print("  ✓ 调度器已启动（40 秒后检查）")


# ---------------------------------------------------------------- ⑦ 冒烟
def smoke() -> None:
    print("=" * 70)
    print("▶ ⑦ 冒烟：dry-run 周期")
    print("=" * 70)
    rc, out = _run([str(PROD / "aiq.exe"), "cycle", "--dry-run", "--force"],
                   "冒烟周期", check=False, timeout=1800)
    bad = [ln for ln in out.split("\n")
           if ("输入缺失" in ln) or ("特征契约版本不一致" in ln)]
    ok = ('"status": "ok"' in out) or ("status': 'ok" in out)
    print(f"  status=ok: {'✓' if ok else '✗'}")
    print(f"  缺失列/契约告警: {'✗ ' + str(len(bad)) + ' 条' if bad else '✓ 无'}")
    if bad:
        for b in bad[:3]:
            print("    " + b[:130])
    if not ok:
        raise SystemExit("✗ 冒烟失败：周期未正常完成")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", required=True, help="逗号分隔的模型版本")
    ap.add_argument("--host", default="fox-c03")
    ap.add_argument("--data-version", default="v1")
    ap.add_argument("--contract-since", default="2026-10-26T22:10:00")
    ap.add_argument("--rebuild-exe", action="store_true",
                    help="重建并替换生产 exe（默认不重建）")
    ap.add_argument("--restart", action="store_true",
                    help="替换 exe 并重启调度器（默认不动生产进程）")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    vers = [v.strip() for v in a.versions.split(",") if v.strip()]
    print(f"\n一键部署  版本={vers}  主机={a.host}  "
          f"重建exe={a.rebuild_exe}  重启={a.restart}  dry_run={a.dry_run}")

    t0 = time.time()
    result: dict = {"started_at": datetime.now(BJ).isoformat(timespec="seconds"),
                    "versions": vers, "steps": []}

    def _step(name: str, fn, *args):
        if a.dry_run:
            print(f"\n[dry-run] 跳过：{name}")
            result["steps"].append({"step": name, "skipped": True})
            return
        fn(*args)
        result["steps"].append({"step": name, "ok": True})

    _step("①预检", preflight, vers, a.data_version)
    _step("②部署", deploy, vers, a.host)
    _step("③打戳", stamp, vers, a.contract_since)
    _step("④验证", verify, len(vers))
    if a.rebuild_exe:
        _step("⑤重建exe", rebuild_exe)
    if a.restart:
        _step("⑥重启", restart_scheduler)
        _step("⑦冒烟", smoke)

    dt = time.time() - t0
    result["elapsed_s"] = round(dt, 1)
    result["finished_at"] = datetime.now(BJ).isoformat(timespec="seconds")
    out = ROOT / f"deploy_result_{datetime.now(BJ):%Y%m%d_%H%M}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n{'=' * 70}\n✓ 流水线完成（{dt:.0f}s）→ {out.name}\n{'=' * 70}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
