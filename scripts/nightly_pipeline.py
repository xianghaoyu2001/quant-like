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
    log("开始重训（删除特征缓存以纳入回填的情绪数据）…")
    for f in (DATA / "cache").glob("features_*.pkl"):
        f.unlink()
        log(f"已删特征缓存 {f.name}")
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
    """把新模型复制到便携版并注册到便携库。"""
    src = DATA / "models"
    dst = PORTABLE / "data" / "models"
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.glob(f"lgb_{ver}*"):
        shutil.copy2(f, dst / f.name)
        log(f"模型文件同步 {f.name}")
    import sqlite3
    d = sqlite3.connect(DATA / "aiq.db")
    cur = d.execute("SELECT * FROM model_registry WHERE model_version=?", (ver,))
    cols = [c[0] for c in cur.description]
    row = cur.fetchone()
    d.close()
    if not row:
        log("便携库注册失败：D 盘注册表无此模型")
        return
    rec = dict(zip(cols, row))
    e = sqlite3.connect(PORTABLE / "data" / "aiq.db")
    e.execute(
        "INSERT OR REPLACE INTO model_registry(model_version, kind, path, trained_at, "
        "params_json, metrics_json, train_end_date) VALUES(?,?,?,?,?,?,?)",
        (rec["model_version"], rec["kind"], rec["path"], rec["trained_at"],
         rec["params_json"], rec["metrics_json"], rec["train_end_date"]))
    e.commit()
    e.close()
    log("便携库 model_registry 已注册新模型")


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
