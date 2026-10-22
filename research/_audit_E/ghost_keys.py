# -*- coding: utf-8 -*-
"""最后一轮：找「代码 .get(\"key\") 读了、但 yaml+schema 都没有」的幽灵配置键。"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

ROOT = Path(r"E:\ai-quant")
sys.path.insert(0, str(ROOT))
from aiq.config_schema import AppConfig

yaml_last: set[str] = set()


def walk(node):
    if isinstance(node, dict):
        for k, v in node.items():
            if isinstance(v, dict):
                walk(v)
            else:
                yaml_last.add(k)


walk(yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8")))
schema_last: set[str] = set()


def walk2(node):
    if isinstance(node, dict):
        for k, v in node.items():
            if isinstance(v, dict):
                walk2(v)
            else:
                schema_last.add(k)


def walk3(node):
    if isinstance(node, dict):
        for k, v in node.items():
            schema_last.add(k)
            if isinstance(v, dict):
                walk3(v)


walk3(AppConfig().model_dump())

SECTIONS = ("paths", "universe", "ml", "llm", "rl", "signals", "risk_rules",
            "backtest", "paper", "push", "schedule", "logging")
pat = re.compile(r"""\.get\(\s*['"]([a-z_][a-z0-9_]*)['"]\s*,""")

hits: dict[str, list[str]] = {}
for p in (ROOT / "aiq").rglob("*.py"):
    if "__pycache__" in p.parts:
        continue
    for i, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if not any(s in line for s in SECTIONS):
            continue
        for m in pat.finditer(line):
            k = m.group(1)
            hits.setdefault(k, []).append(f"{p.relative_to(ROOT)}:{i}")

print("key  (代码 .get 读到, 且同行出现配置段名)  ->  位置")
for k in sorted(hits):
    in_y = k in yaml_last
    in_s = k in schema_last
    if not in_y and not in_s:
        print(f"GHOST   {k:34s} {', '.join(hits[k][:4])}")
    elif not in_y:
        print(f"SCHEMA  {k:34s} {', '.join(hits[k][:4])}")
