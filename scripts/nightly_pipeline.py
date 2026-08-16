"""夜间全自动流水线（用户睡觉后执行）：

  回填等待 → 删特征缓存（情绪数据已变） → 重训 LightGBM（D 盘开发库）
  → 同步新模型到便携版（E 盘库+models） → 重新打包 exe → 停止旧便携进程
  → 部署新 exe → 重启调度器+面板。

保证：用户次日醒来，便携版（E:\\aiq-portable）运行的是最新程序与最新模型。

运行：python scripts/nightly_pipeline.py（后台 nohup）
"""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
VENV = pathlib.Path(r"D:/ai-quant-data/venv/Scripts/python.exe")
DATA = pathlib.Path(r"D:/ai-quant-data")
PORTABLE = pathlib.Path(r"E:/aiq-portable")
LOG = DATA / "logs" / "nightly.log"


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def wait_backfill(timeout_min: int = 100) -> None:
    """等待情绪回填完成：lhb_record 天数稳定且 >= 40，或超时。"""
    import sqlite3
    db = DATA / "aiq.db"
    def days() -> int:
        try:
            c = sqlite3.connect(db)
            n = c.execute("SELECT COUNT(DISTINCT trade_date) FROM lhb_record").fetchone()[0]
            c.close()
            return int(n)
        except Exception:  # noqa: BLE001
            return -1
    stable = 0
    prev = days()
    t0 = time.time()
    while time.time() - t0 < timeout_min * 60:
        time.sleep(60)
        cur = days()
        if cur == prev and cur >= 40:
            stable += 1
            if stable >= 3:
                log(f"回填完成确认：lhb_record {cur} 天")
                return
        else:
            stable = 0
        prev = cur
        log(f"等待回填… lhb_record={cur} 天")
    log("回填等待超时，继续（数据不足则模型情绪特征列自动跳过）")


def run_training() -> str:
    log("开始重训…")
    # P（2026-08-16 修正）：不再删除特征缓存——缓存 redesign 后存"原始特征"，
    # 情绪/横截面在读取时后处理（pipeline.compute_features_cached），情绪回填
    # 无需删缓存；旧逻辑每周白白触发 ~25 分钟全量重算。仅在特征代码变更
    # （缓存键含 mtime）时自然全量重建。
    r = subprocess.run([str(VENV), "-c",
                        "from aiq.pipeline.train import run_training; "
                        "print(run_training(), flush=True)"],
                       capture_output=True, text=True, timeout=4 * 3600)
    if r.returncode != 0:
        log(f"重训失败：{r.stderr[-2000:]}")
        raise SystemExit(1)
    ver = r.stdout.strip().splitlines()[-1]
    log(f"重训完成：{ver}")
    return ver


def sync_model_to_portable(ver: str) -> None:
    """把新模型三件套（全量 + bull/bear，含 _sel/seed 文件）复制到便携版并注册。

    P（2026-08-16 修复）：此前只注册全量行且 INSERT 漏 regime/status 列——
    bull/bear 子模型文件复制了但注册表无行（便携库 latest_model 永远选不到），
    同步过去的行 regime 恒 NULL（若手动补行也会被当全量模型加载）。
    """
    src = DATA / "models"
    dst = PORTABLE / "data" / "models"
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.glob(f"lgb_{ver}*"):
        shutil.copy2(f, dst / f.name)
        log(f"模型文件同步 {f.name}")
    import sqlite3
    d = sqlite3.connect(DATA / "aiq.db")
    cols = [r[1] for r in d.execute("PRAGMA table_info(model_registry)")]
    vers = [ver, f"{ver}_bull", f"{ver}_bear"]
    q = ",".join("?" * len(vers))
    rows = d.execute(
        f"SELECT {','.join(cols)} FROM model_registry WHERE model_version IN ({q})",
        vers).fetchall()
    d.close()
    if not rows:
        log("便携库注册失败：D 盘注册表无此模型")
        return
    e = sqlite3.connect(PORTABLE / "data" / "aiq.db")
    for row in rows:
        e.execute(
            f"INSERT OR REPLACE INTO model_registry({','.join(cols)}) "
            f"VALUES({','.join('?' * len(cols))})", tuple(row))
    e.commit()
    e.close()
    log(f"便携库 model_registry 已注册 {len(rows)} 行（全量+bull/bear，含 regime）")


def build() -> None:
    log("重新打包 exe（约 12 分钟）…")
    r = subprocess.run([str(VENV), "scripts/build_portable.py"],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=2 * 3600)
    if r.returncode != 0:
        log(f"打包失败：{r.stdout[-1500:]}{r.stderr[-1500:]}")
        raise SystemExit(1)
    log("打包完成")


def restart_portable() -> None:
    log("停止旧便携进程…")
    subprocess.run(["taskkill", "/F", "/IM", "aiq.exe"], capture_output=True)
    subprocess.run(["taskkill", "/F", "/IM", "aiq-dashboard.exe"], capture_output=True)
    time.sleep(3)
    log("部署新 exe…")
    r = subprocess.run([str(VENV), "scripts/deploy_portable.py"],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=600)
    log(r.stdout[-800:] or "部署输出为空")
    log("启动调度器与面板…")
    subprocess.run(["powershell", "-Command",
                    "Start-Process -FilePath 'E:\\aiq-portable\\aiq.exe' -ArgumentList 'run' "
                    "-WorkingDirectory 'E:\\aiq-portable' -WindowStyle Hidden"])
    subprocess.run(["powershell", "-Command",
                    "Start-Process -FilePath 'E:\\aiq-portable\\aiq-dashboard.exe' "
                    "-WorkingDirectory 'E:\\aiq-portable' -WindowStyle Hidden"])
    time.sleep(30)
    r = subprocess.run(["curl", "-s", "http://localhost:8501/_stcore/health"],
                       capture_output=True, text=True, timeout=30)
    log(f"面板健康检查：{r.stdout or 'FAIL'}")
    pid = (PORTABLE / "data" / "scheduler.pid").read_text().strip() if (PORTABLE / "data" / "scheduler.pid").exists() else "?"
    log(f"调度器 PID：{pid}")


def main() -> int:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log("==== 夜间流水线启动 ====")
    wait_backfill()
    ver = run_training()
    sync_model_to_portable(ver)
    build()
    restart_portable()
    log("==== 夜间流水线全部完成：便携版已更新并运行 ====")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
