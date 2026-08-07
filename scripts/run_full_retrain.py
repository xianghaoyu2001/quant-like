"""全市场重训入口（detached 运行，无超时）：python scripts/run_full_retrain.py"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)])

from aiq.pipeline.train import run_training  # noqa: E402

if __name__ == "__main__":
    v = run_training()
    print("FINAL_MODEL_VERSION:", v)
