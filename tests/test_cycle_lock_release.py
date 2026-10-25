"""P2-23 回归锁：`run_cycle` 的收尾段必须在 `finally` 里释放周期锁。

旧实现是 `prog → log_cycle → _release_cycle_lock` 直线排列——`store.log_cycle`
一抛异常（SQLite busy_timeout 在并发写时可能耗尽），线程锁永不释放，本进程后续
**所有**周期都会被"已有周期在本进程运行中"永久跳过，只能重启进程。

本测试用 **AST 静态断言**检查生产源码结构（而非重写一遍逻辑自证）：
在 `run_cycle` 函数体内，`_release_cycle_lock(...)` 必须出现在某个 `try` 的
`finally` 块里；且不得再出现在 `finally` 之外（否则说明还在走直线收尾）。
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "aiq" / "pipeline" / "cycle.py"


def _run_cycle_node() -> ast.FunctionDef:
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "run_cycle":
            return node
    raise AssertionError("未找到 run_cycle")


def _calls_release(node: ast.AST) -> bool:
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            name = getattr(f, "id", None) or getattr(f, "attr", None)
            if name == "_release_cycle_lock":
                return True
    return False


def test_release_is_inside_finally():
    fn = _run_cycle_node()
    finally_blocks = [h for t in ast.walk(fn)
                      if isinstance(t, ast.Try) for h in t.finalbody]
    assert finally_blocks, "run_cycle 里没有任何 try/finally"
    assert any(_calls_release(b) for b in finally_blocks), (
        "run_cycle 的 finally 块里没有 _release_cycle_lock —— 收尾抛异常时锁会泄漏（P2-23）")


def test_release_not_called_outside_finally():
    """除 finally 外不得再出现（否则仍是直线收尾，异常路径会漏）。"""
    fn = _run_cycle_node()
    in_finally = set()
    for t in ast.walk(fn):
        if isinstance(t, ast.Try):
            for b in t.finalbody:
                for n in ast.walk(b):
                    in_finally.add(id(n))
    outside = [n for n in ast.walk(fn)
               if isinstance(n, ast.Call) and id(n) not in in_finally
               and (getattr(n.func, "id", None) or getattr(n.func, "attr", None))
               == "_release_cycle_lock"]
    assert not outside, f"`_release_cycle_lock` 有 {len(outside)} 处在 finally 之外（P2-23）"
