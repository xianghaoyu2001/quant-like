# -*- coding: utf-8 -*-
"""task-12 探查：prediction 表结构 / 轨归属 / 每日截面 / 前向日线可得性。只读。"""
import os
import sys

os.environ.setdefault("AIQ_CONFIG", r"E:\aiq-portable\config\config.yaml")
os.environ.setdefault("AIQ_ENV", r"E:\aiq-portable\.env")
sys.path.insert(0, r"E:\ai-quant")

import pandas as pd

from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore
from pathlib import Path

cfg = load_config()
store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])

print("== prediction 表结构 ==")
cols = [(r["name"], r["type"]) for r in store.query("PRAGMA table_info(prediction)")]
print(cols)
n = store.query_one("SELECT COUNT(*) n FROM prediction")["n"]
print("总行数:", n)

print("\n== 按 model_version / profile 分组 ==")
for r in store.query("""SELECT model_version, profile, COUNT(*) n,
        COUNT(DISTINCT date) nd, MIN(date) a, MAX(date) b
        FROM prediction GROUP BY model_version, profile ORDER BY n DESC"""):
    print("  ", dict(r))

print("\n== 按日 × model_version ==")
rows = store.query("""SELECT date, model_version, profile, COUNT(*) n
        FROM prediction GROUP BY date, model_version ORDER BY date, n DESC""")
df = pd.DataFrame([dict(r) for r in rows])
if not df.empty:
    piv = df.pivot_table(index="date", columns="model_version", values="n",
                         aggfunc="sum", fill_value=0)
    print(piv.to_string())
    print("\ndate 数:", df["date"].nunique(), " 日期范围:", df["date"].min(), "->", df["date"].max())

print("\n== score 分布（按 model_version）==")
for r in store.query("""SELECT model_version, COUNT(*) n, MIN(score) mn, MAX(score) mx,
        AVG(score) avg, COUNT(DISTINCT score) nun
        FROM prediction GROUP BY model_version"""):
    print("  ", dict(r))

print("\n== 样本：最新一日的 top10（main 轨）==")
for r in store.query("""SELECT symbol, date, model_version, score, rank, profile
        FROM prediction WHERE model_version='20261023_053247_main'
        ORDER BY date DESC, score DESC LIMIT 12"""):
    print("  ", dict(r))

print("\n== rank 列语义（是否已排序/1-based）==")
for r in store.query("""SELECT symbol, score, rank FROM prediction
        WHERE model_version='20261023_053247_main'
          AND date=(SELECT MAX(date) FROM prediction) ORDER BY score DESC LIMIT 5"""):
    print("  ", dict(r))

print("\n== daily_bar 覆盖（预测涉及的 symbol）==")
syms = {r["symbol"] for r in store.query("SELECT DISTINCT symbol FROM prediction")}
print("预测涉及 symbol 数:", len(syms))
r = store.query_one("SELECT MIN(trade_date) a, MAX(trade_date) b, COUNT(*) n FROM daily_bar")
print("daily_bar:", dict(r))
miss = [s for s in list(syms)[:4000]
        if not store.query_one("SELECT 1 FROM daily_bar WHERE symbol=? LIMIT 1", (s,))]
print("无日线的 symbol 数（抽样）:", len(miss), miss[:8])

print("\n== recommendation 表（214 笔路径）==")
for r in store.query("""SELECT action, COUNT(*) n, COUNT(DISTINCT ts) nt
        FROM recommendation GROUP BY action"""):
    print("  ", dict(r))
print("  有 target_qty 的 buy:", store.query_one(
    "SELECT COUNT(*) n FROM recommendation WHERE action='buy' AND target_qty IS NOT NULL")["n"])

print("\n== paper_trade（真实成交）==")
for r in store.query("""SELECT side, COUNT(*) n, MIN(ts) a, MAX(ts) b
        FROM paper_trade GROUP BY side"""):
    print("  ", dict(r))
