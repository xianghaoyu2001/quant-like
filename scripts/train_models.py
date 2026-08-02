"""训练 LightGBM。等价于 python -m aiq.cli train。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.pipeline.train import run_training  # noqa: E402


if __name__ == "__main__":
    run_training()
