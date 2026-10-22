# -*- coding: utf-8 -*-
"""反向审计：抽取 aiq/ 里所有对配置 dict 的 key 访问，与 config.yaml + schema 求差集。

输出三类：
  A) 代码读了、yaml 没写、schema 也没声明  → 幽灵键（默认值藏在代码里）
  B) 代码读了、yaml 没写，但 schema 有默认值 → 靠 pydantic 默认值
  C) yaml 写了、代码没读                    → 死配置
"""
from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(r"E:\ai-quant")
CFG = ROOT / "config" / "config.yaml"

raw = yaml.safe_load(CFG.read_text(encoding="utf-8"))
yaml_leaves: dict[str, str] = {}


def walk(node, prefix=""):
    if isinstance(node, dict):
        for k, v in node.items():
            walk(v, f"{prefix}{k}.")
    else:
        yaml_leaves[prefix[:-1]] = "(present)"


walk(raw)

# schema 叶子键（父路径 -> 子键），用于判断「schema 有默认值」
sys.path.insert(0, str(ROOT))
from aiq.config_schema import AppConfig  # noqa: E402

schema_dump = AppConfig().model_dump()
schema_leaves: set[str] = set()


def walk2(node, prefix=""):
    if isinstance(node, dict):
        for k, v in node.items():
            walk2(v, f"{prefix}{k}.")
    else:
        schema_leaves.add(prefix[:-1])


walk2(schema_dump)

# 代码访问点
accessors: list[tuple[str, int, str, str]] = []   # file, line, key, code
pat = re.compile(
    r"""(?:(?:cfg|_cfg|config|conf|_conf|cfg\[[^\]]*\])\s*(?:\[\s*['"]([A-Za-z_][A-Za-z0-9_]*)['"]\s*\]"""
    r"""|\.get\(\s*['"]([A-Za-z_][A-Za-z0-9_]*)['"]))""")

py = [p for p in (ROOT / "aiq").rglob("*.py") if "__pycache__" not in p.parts]
for p in py:
    for i, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        for m in pat.finditer(line):
            key = m.group(1) or m.group(2)
            accessors.append((str(p.relative_to(ROOT)), i, key, line.strip()[:110]))

code_keys = {k for _f, _l, k, _c in accessors}
# yaml/schema 里出现的所有末级键
yaml_last = {k.split(".")[-1] for k in yaml_leaves}
schema_last = {k.split(".")[-1] for k in schema_leaves}

ghost = sorted(k for k in code_keys if k not in yaml_last and k not in schema_last)
schema_only = sorted(k for k in code_keys if k not in yaml_last and k in schema_last)
dead = sorted(k for k in yaml_last if k not in code_keys)

print("=" * 70)
print("A) 幽灵键（代码读了，yaml+schema 都没有）:", len(ghost))
for k in ghost:
    locs = [f"{f}:{l}" for f, l, kk, _ in accessors if kk == k][:4]
    print(f"  {k:34s} {', '.join(locs)}")

print("=" * 70)
print("B) schema 有默认值 / yaml 没写:", len(schema_only))
for k in schema_only:
    locs = [f"{f}:{l}" for f, l, kk, _ in accessors if kk == k][:3]
    print(f"  {k:34s} {', '.join(locs)}")

print("=" * 70)
print("C) yaml 写了，代码（按启发式）未读:", len(dead))
print("  " + ", ".join(dead))

io.open(ROOT / "research" / "_audit_E" / "reverse_matrix.txt", "w", encoding="utf-8").write(
    "\n".join(f"{k}\t{len([1 for f,l,kk,c in accessors if kk==k])}\t" +
              "; ".join(f"{f}:{l}" for f, l, kk, c in accessors if kk == k)
              for k in sorted(code_keys)))
