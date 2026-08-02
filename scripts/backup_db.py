"""数据库热备份（便携版 P2-专项）：训练/回测/大更新前自动备份。

用 sqlite3 backup API（在线备份，不锁库），保留最近 N 份。
运行：python scripts/backup_db.py [--keep 3]
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from aiq.config import load_config  # noqa: E402


def backup(keep: int = 3) -> pathlib.Path:
    import sqlite3
    from aiq.common.timezone import now
    cfg = load_config()
    data_dir = pathlib.Path(cfg["paths"]["data_dir"])
    db = data_dir / cfg["paths"]["db_file"]
    if not db.exists():
        raise FileNotFoundError(f"数据库不存在: {db}")
    backup_dir = data_dir / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = now().strftime("%Y%m%d_%H%M%S")
    out = backup_dir / f"aiq_{stamp}.db"
    src = sqlite3.connect(str(db))
    dst = sqlite3.connect(str(out))
    with dst:
        src.backup(dst)
    dst.close()
    src.close()
    # 清理旧备份（保留最近 keep 份）
    olds = sorted(backup_dir.glob("aiq_*.db"))
    for f in olds[:-keep]:
        f.unlink(missing_ok=True)
    # 冷备数据文件体积
    size_mb = out.stat().st_size / 1e6
    print(f"已备份 → {out}（{size_mb:.0f} MB），保留最近 {keep} 份")
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", type=int, default=3)
    args = parser.parse_args()
    backup(keep=args.keep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
