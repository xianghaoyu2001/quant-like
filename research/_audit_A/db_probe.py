# -*- coding: utf-8 -*-
"""只读审计探针：schema / 索引 / 行数 / 新鲜度 / 断档。绝不写库。"""
from __future__ import annotations

import json
import sqlite3
import sys

DB = "E:/aiq-portable/data/aiq.db"

con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=10)
con.row_factory = sqlite3.Row
cur = con.cursor()


def q(sql, params=()):
    return [dict(r) for r in cur.execute(sql, params).fetchall()]


out = {}

# 1) 全部对象
out["tables"] = [r["name"] for r in q(
    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
out["views"] = [r["name"] for r in q(
    "SELECT name FROM sqlite_master WHERE type='view' ORDER BY name")]
out["indexes"] = [dict(r) for r in q(
    "SELECT name, tbl_name, sql FROM sqlite_master WHERE type='index' AND sql IS NOT NULL ORDER BY tbl_name, name")]
out["auto_indexes"] = [dict(r) for r in q(
    "SELECT name, tbl_name FROM sqlite_master WHERE type='index' AND sql IS NULL ORDER BY tbl_name")]

# 2) 每表 schema + 行数
schema = {}
counts = {}
for t in out["tables"]:
    schema[t] = [dict(r) for r in q(f"PRAGMA table_info('{t}')")]
    try:
        counts[t] = q(f"SELECT COUNT(*) AS n FROM '{t}'")[0]["n"]
    except Exception as e:  # noqa: BLE001
        counts[t] = f"ERR {e}"
out["schema"] = schema
out["counts"] = counts

# 3) page / 体积
out["page"] = q("PRAGMA page_count")[0], q("PRAGMA page_size")[0]
try:
    out["dbstat"] = sorted(
        [dict(r) for r in q("SELECT name, SUM(pgsize) AS bytes, COUNT(*) AS pages FROM dbstat GROUP BY name")],
        key=lambda x: -x["bytes"])[:40]
except Exception as e:  # noqa: BLE001
    out["dbstat"] = f"ERR {e}"

# 4) data_version 分布
out["data_versions"] = q(
    "SELECT data_version, COUNT(*) AS n, MIN(trade_date) AS mn, MAX(trade_date) AS mx "
    "FROM daily_bar GROUP BY data_version")
out["dv_instrument"] = q("SELECT COUNT(*) AS n FROM instrument")
out["dv_valuation"] = q(
    "SELECT data_version, COUNT(*) AS n, MIN(trade_date) AS mn, MAX(trade_date) AS mx "
    "FROM daily_valuation GROUP BY data_version")
out["dv_fundamental"] = q(
    "SELECT data_version, COUNT(*) AS n, MIN(announce_date) AS mn, MAX(announce_date) AS mx "
    "FROM fundamental GROUP BY data_version")

print(json.dumps(out, ensure_ascii=False, default=str, indent=1))
con.close()
