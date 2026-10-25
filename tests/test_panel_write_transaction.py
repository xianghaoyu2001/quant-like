"""P2-29 回归锁：面板的手动记账/重置账本必须在**单个事务**内完成。

背景（2026-10-25 审查）：`reset_paper` 4 条语句、`record_manual_trade` 3 次独立
提交各自 autocommit——中途崩溃即复现账本第三节修过的"成交已记、持仓缺失"类
不一致。`SqliteStore.transaction()` 早已实现（嵌套 + 重入锁），只是没被用。

本测试用 AST 检查源码结构（不依赖 Streamlit 运行时）。
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def _func(name: str) -> ast.FunctionDef:
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"未找到函数 {name}")


def _has_store_transaction(fn: ast.FunctionDef) -> bool:
    for n in ast.walk(fn):
        if isinstance(n, ast.With):
            for item in n.items:
                ce = item.context_expr
                if (isinstance(ce, ast.Call)
                        and getattr(ce.func, "attr", None) == "transaction"):
                    return True
    return False


def test_reset_paper_uses_transaction():
    assert _has_store_transaction(_func("reset_paper")), (
        "reset_paper 的 4 条写库未包在 store.transaction() 里（P2-29 复发）")


def test_record_manual_trade_uses_transaction():
    assert _has_store_transaction(_func("record_manual_trade")), (
        "record_manual_trade 的现金/持仓/成交三表写入未包在事务里（P2-29 复发）")


def test_store_transaction_rollback_semantics(store):
    """机制本身：事务内抛异常必须全部回滚（上面两条依赖它）。"""
    store.execute("CREATE TABLE IF NOT EXISTS _tx_probe(k TEXT PRIMARY KEY, v INT)")
    store.execute("DELETE FROM _tx_probe")
    try:
        with store.transaction():
            store.execute("INSERT INTO _tx_probe VALUES('a', 1)")
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert store.query_one("SELECT COUNT(*) n FROM _tx_probe")["n"] == 0, (
        "事务未回滚——store.transaction() 语义有问题")
    # 正常提交
    with store.transaction():
        store.execute("INSERT INTO _tx_probe VALUES('b', 2)")
    assert store.query_one("SELECT COUNT(*) n FROM _tx_probe")["n"] == 1
