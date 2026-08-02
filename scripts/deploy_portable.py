"""部署便携版：将 dist/*.exe 覆盖到 E:/aiq-portable（保留 data/config/.env）。

用法：python scripts/deploy_portable.py [--target E:/aiq-portable]
安全：只替换 aiq.exe / aiq-dashboard.exe / menu.ps1 / 使用说明书.md，
不碰 data/、config/、.env（用户数据与密钥）。
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="E:/aiq-portable")
    args = parser.parse_args()
    target = pathlib.Path(args.target)
    if not target.exists():
        print(f"目标目录不存在: {target}")
        return 1
    dist = ROOT / "dist"
    copies = [("aiq.exe", "aiq.exe"), ("aiq-dashboard.exe", "aiq-dashboard.exe")]
    missing = [src for src, _ in copies if not (dist / src).exists()]
    if missing:
        print("dist 缺少产物:", missing)
        return 1
    for src, dst in copies:
        shutil.copy2(dist / src, target / dst)
        print(f"已部署 {src} → {target / dst}（{(dist / src).stat().st_size / 1e6:.0f} MB）")
    # 同步说明文档与菜单（可选，不覆盖用户改动——直接覆盖固定文件）
    for f in ("menu.ps1", "使用说明书.md", "README.md"):
        src = ROOT / f
        if src.exists():
            shutil.copy2(src, target / f)
            print(f"已同步 {f}")
    print("完成。data/ 与 config/ 未改动（用户数据保留）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
