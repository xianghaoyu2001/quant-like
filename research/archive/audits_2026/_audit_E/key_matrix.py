# -*- coding: utf-8 -*-
"""审计脚本：把 config.yaml 的每个叶子 key 映射到消费它的代码 file:line。

启发式：找 "key" / 'key' 字面量出现处；父级 key 名出现在 ±6 行窗口内才算命中
（避免 "level"/"file"/"enabled" 这类通用名铺满全表）。人工复核在报告里做。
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
SEARCH_DIRS = [ROOT / "aiq", ROOT / "scripts", ROOT / "dashboard", ROOT / "tests"]

raw = yaml.safe_load(CFG.read_text(encoding="utf-8"))

leaves: list[tuple[str, object]] = []


def walk(node, prefix=""):
    if isinstance(node, dict):
        for k, v in node.items():
            walk(v, f"{prefix}{k}.")
    else:
        leaves.append((prefix[:-1], node))


walk(raw)

files: list[Path] = []
for d in SEARCH_DIRS:
    if d.exists():
        files.extend(p for p in d.rglob("*.py") if "__pycache__" not in p.parts)

texts: dict[Path, list[str]] = {}
for p in files:
    try:
        texts[p] = p.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        pass


def find_hits(path: str) -> list[tuple[str, int, str]]:
    parts = path.split(".")
    key = parts[-1]
    parents = parts[:-1]
    pat = re.compile(r"""['"]%s['"]""" % re.escape(key))
    hits = []
    for p, lines in texts.items():
        for i, line in enumerate(lines):
            if not pat.search(line):
                continue
            lo, hi = max(0, i - 6), min(len(lines), i + 7)
            window = "\n".join(lines[lo:hi])
            if parents and not any(re.search(r"""['"]?%s['"]?""" % re.escape(x), window)
                                   for x in parents):
                continue
            hits.append((str(p.relative_to(ROOT)), i + 1, line.strip()[:120]))
    return hits


out = []
for path, val in leaves:
    hits = find_hits(path)
    out.append({"key": path, "value": val, "n_hits": len(hits),
                "hits": [{"file": f, "line": ln, "code": c} for f, ln, c in hits]})

(ROOT / "research" / "_audit_E" / "key_matrix.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", len(out), "keys")
