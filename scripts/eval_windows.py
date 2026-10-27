# -*- coding: utf-8 -*-
"""薄兼容层（S2 收敛，2026-10-27）：实现已迁至 scripts/eval_model.py 的 eval_windows_main()。

历史命令行不变：

    python scripts/eval_windows.py --track main --models A,B --windows 3

本文件保留 cost_rate_from_cfg / _daily_alpha / _paired 的 re-export ——
tests/test_eval_audit_fixes.py 用 importlib 按路径加载本文件并直接调用这三个名字，
不能断链。新代码请直接用 scripts/eval_model.py。
"""
from __future__ import annotations

import sys
from pathlib import Path

for _p in (str(Path(__file__).resolve().parent),
           str(Path(__file__).resolve().parent.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_model import (  # noqa: E402,F401
    _daily_alpha,
    _paired,
    cost_rate_from_cfg,
    eval_windows_main,
)


def main() -> int:
    return eval_windows_main()


if __name__ == "__main__":
    raise SystemExit(main())
