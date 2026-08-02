"""初始化数据库与成分股。等价于 python -m aiq.cli init。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.cli import cmd_init  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(cmd_init(None))
