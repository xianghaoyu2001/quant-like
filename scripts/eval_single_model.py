# -*- coding: utf-8 -*-
"""薄兼容层（S2 收敛，2026-10-27）：实现已迁至 scripts/eval_model.py 的 eval_single_main()。

历史命令行不变：

    python scripts/eval_single_model.py --ver <ver> --days 162 [--track main] [--out x.json]

背景（随实现一并迁移，此处保留摘要）：训练脚本记录的 ic_test 依赖训练当时数据；
turnover 量纲污染等数据修复后必须重算，才能知道模型的真实能力。
新代码请直接用 scripts/eval_model.py single。
"""
from __future__ import annotations

import sys
from pathlib import Path

for _p in (str(Path(__file__).resolve().parent),
           str(Path(__file__).resolve().parent.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_model import eval_single_main, hac_se_legacy as _hac_se  # noqa: E402,F401


def main() -> int:
    return eval_single_main()


if __name__ == "__main__":
    raise SystemExit(main())
