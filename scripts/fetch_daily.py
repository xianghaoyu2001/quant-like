"""盘后增量更新日线/财务。等价于 python -m aiq.cli fetch。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.scheduler.jobs import daily_update  # noqa: E402


if __name__ == "__main__":
    daily_update()
