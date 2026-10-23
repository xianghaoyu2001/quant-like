# -*- coding: utf-8 -*-
"""turn2 探针1：停牌候选剖析 + 北交所/ST 组合 + 5 只长停牌股候选。"""
from __future__ import annotations

import json
import sqlite3

CON = sqlite3.connect("file:E:/aiq-portable/data/aiq.db?mode=ro", uri=True, timeout=20)
CON.row_factory = sqlite3.Row
C = CON.cursor()


def q(sql, p=()):
    return [dict(r) for r in C.execute(sql, p).fetchall()]


def one(sql, p=()):
    r = p and C.execute(sql, p).fetchall() or C.execute(sql).fetchall()
    return dict(r[0]) if r else None


out = {}
CAND = "(volume IS NULL OR volume<=0) AND open=close AND suspended=0"

# 1) 候选构成：volume NULL vs 0；是否含指数
out["cand_split"] = one(
    f"SELECT COUNT(*) n, SUM(volume IS NULL) vol_null, SUM(volume=0) vol_zero, "
    f"SUM(symbol='000300') idx_rows, COUNT(DISTINCT symbol) ns FROM daily_bar WHERE {CAND}")
out["cand_by_source"] = q(
    f"SELECT source, COUNT(*) n, SUM(volume IS NULL) vol_null FROM daily_bar WHERE {CAND} "
    f"GROUP BY source ORDER BY n DESC")
out["cand_by_year_src"] = q(
    f"SELECT substr(trade_date,1,4) y, source, COUNT(*) n FROM daily_bar WHERE {CAND} "
    f"GROUP BY y, source ORDER BY y DESC, n DESC")

# 2) 候选里 open/close 是否真有值（排除双 NULL）
out["cand_null_price"] = one(
    f"SELECT SUM(open IS NULL) o_null, SUM(close IS NULL) c_null, "
    f"SUM(open>0 AND open=close) ok FROM daily_bar WHERE {CAND}")

# 3) 连续停牌天数分布（候选行按 symbol 的连续段长度）
out["cand_streaks"] = q(f"""
WITH c AS (SELECT symbol, trade_date, 1 AS s FROM daily_bar WHERE {CAND}),
g AS (SELECT symbol, trade_date, s,
        ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY trade_date) -
        ROW_NUMBER() OVER (PARTITION BY symbol, s ORDER BY trade_date) AS grp FROM c)
SELECT len, COUNT(*) segs, SUM(len) rows_n FROM (
  SELECT symbol, grp, COUNT(*) len FROM g GROUP BY symbol, grp
) GROUP BY len ORDER BY len DESC LIMIT 15""")

# 4) 最长停牌段 Top 10（抽查对象）
out["longest_streaks"] = q(f"""
WITH c AS (SELECT symbol, trade_date, 1 AS s FROM daily_bar WHERE {CAND}),
g AS (SELECT symbol, trade_date, s,
        ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY trade_date) -
        ROW_NUMBER() OVER (PARTITION BY symbol, s ORDER BY trade_date) AS grp FROM c),
seg AS (SELECT symbol, MIN(trade_date) d0, MAX(trade_date) d1, COUNT(*) len
        FROM g GROUP BY symbol, grp)
SELECT symbol, d0, d1, len FROM seg ORDER BY len DESC LIMIT 10""")

# 5) 北交所 ST 组合
out["bse_st"] = one("SELECT COUNT(*) n, SUM(is_st) st FROM instrument WHERE board='920'")
out["bse_st_syms"] = q("SELECT symbol, name, is_st FROM instrument WHERE board='920' AND is_st=1")

# 6) 已有 suspended=1 的 40 行长什么样
out["susp1_rows"] = q(
    "SELECT symbol, trade_date, volume, open, close, source FROM daily_bar "
    "WHERE suspended=1 ORDER BY trade_date DESC LIMIT 12")
out["susp1_by_source"] = q(
    "SELECT source, COUNT(*) n FROM daily_bar WHERE suspended=1 GROUP BY source")

# 7) 交易日/成交量口径：候选行的 amount
out["cand_amount"] = one(f"SELECT SUM(amount IS NULL) amt_null, SUM(amount=0) amt_zero FROM daily_bar WHERE {CAND}")

# 8) 2026-10 之后的候选（新数据是否也缺）
out["cand_recent"] = q(
    f"SELECT trade_date, COUNT(*) n FROM daily_bar WHERE {CAND} AND trade_date>='2026-09-01' "
    f"GROUP BY trade_date ORDER BY trade_date")

print(json.dumps(out, ensure_ascii=False, default=str, indent=1))
CON.close()
