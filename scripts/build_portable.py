"""便携版打包脚本：aiq.exe + aiq-dashboard.exe（PyInstaller）。

用法：python scripts/build_portable.py [--skip-dashboard]
产物：dist/aiq.exe、dist/aiq-dashboard.exe（单文件，含全部依赖）
部署：scripts/deploy_portable.py 覆盖 E:/aiq-portable（保留 data/config/.env）
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
VENV = pathlib.Path(r"D:/ai-quant-data/venv/Scripts")
PYINST = VENV / "pyinstaller.exe"


def _build(spec: str) -> float:
    t0 = time.time()
    print(f"[build] 开始 {spec} ...")
    r = subprocess.run([str(PYINST), "--noconfirm", "--clean", str(spec)],
                       cwd=str(ROOT), capture_output=True, text=True)
    dt = time.time() - t0
    if r.returncode != 0:
        print(r.stdout[-3000:])
        print(r.stderr[-3000:])
        raise SystemExit(f"打包失败: {spec}（{dt:.0f}s）")
    print(f"[build] 完成 {spec}（{dt:.0f}s）")
    return dt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-dashboard", action="store_true")
    args = parser.parse_args()
    if not PYINST.exists():
        print(f"pyinstaller 不存在: {PYINST}（先 pip install pyinstaller）")
        return 1
    t0 = time.time()
    _build("build/aiq.spec")
    if not args.skip_dashboard:
        _build("build/aiq-dashboard.spec")
    print(f"[build] 全部完成（{time.time() - t0:.0f}s），产物：")
    for f in sorted((ROOT / "dist").glob("*.exe")):
        print(f"  {f}  {f.stat().st_size / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
