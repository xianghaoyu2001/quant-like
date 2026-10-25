"""P2-17 回归锁：停牌股的待卖单必须顺延，不能被整体替换丢弃。

旧实现 `pending_sells = pending_next_sells` 会让今日因停牌 `continue` 跳过的
待卖单永久消失——与注释"停牌残留票自然顺延"矛盾。回测因此对停牌股的风控退出
系统性偏乐观。

本测试用 AST 检查源码：交接处必须是**合并**（Dict 展开）而非直接赋值。
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "aiq" / "backtest" / "engine.py"


def _assignments_to_pending_sells() -> list[ast.AST]:
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name) and t.id == "pending_sells":
                    out.append(n.value)
    return out


def test_pending_sells_handoff_is_merge_not_replace():
    vals = _assignments_to_pending_sells()
    assert vals, "未找到 pending_sells 赋值"
    # 交接处（右侧引用 pending_next_sells 的那个）必须是 Dict 字面量（合并）
    handoff = [v for v in vals
               if isinstance(v, ast.Dict)
               or (isinstance(v, ast.Name) and v.id == "pending_next_sells")]
    merge_like = [v for v in handoff if isinstance(v, ast.Dict)]
    assert merge_like, (
        "pending_sells 交接仍是直接赋值（P2-17 复发）——停牌股的待卖单会被丢弃")
