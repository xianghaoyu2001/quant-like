# -*- coding: utf-8 -*-
"""task-12 探查 2：决策日清单 / 每股模型选择 / 前向日线预算 / 推荐路径样本。只读。"""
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

dates = [r["date"] for r in store.query(
    "SELECT DISTINCT date FROM prediction ORDER BY date")]
print("决策日 %d 个：" % len(dates))
print(" ", dates)

all_dates = [r["trade_date"] for r in store.query(
    "SELECT DISTINCT trade_date FROM daily_bar ORDER BY trade_date")]
idx = {d: i for i, d in enumerate(all_dates)}
print("\n== 每个决策日的模型构成 + 前向日线预算 ==")
print("%-12s %-30s %6s %6s %5s" % ("date", "model_version(取行数最多)", "rows", "fwd", "board"))
for d in dates:
    rows = store.query(
        "SELECT model_version, profile, COUNT(*) n FROM prediction WHERE date=? "
        "GROUP BY model_version, profile ORDER BY n DESC", (d,))
    tot = sum(r["n"] for r in rows)
    fwd = len(all_dates) - 1 - idx.get(d, -1) if d in idx else -1
    print("%-12s %-30s %6d %6d   %s" % (
        d, rows[0]["model_version"][:30], tot, fwd,
        " / ".join("%s:%s=%d" % (r["model_version"][-14:], r["profile"], r["n"])
                   for r in rows[:3])))

print("\n== 每日每轨候选数（按 symbol 前缀分轨去重）==")
sym_rows = store.query("SELECT date, symbol, model_version, profile, score FROM prediction")
df = pd.DataFrame([dict(r) for r in sym_rows])
df["track"] = ["star" if s[:3] in ("688", "689") else "main" for s in df["symbol"]]
print(df.groupby(["date", "track"]).size().unstack(fill_value=0).to_string())

print("\n== 同 (date,symbol) 多模型的重复情况 ==")
dup = df.groupby(["date", "symbol"]).size()
print("重复对数:", int((dup > 1).sum()), " / 总对数:", len(dup),
      " 最大重复:", int(dup.max()))
print("重复样例:")
print(df[df.set_index(["date", "symbol"]).index.isin(dup[dup > 2].index[:3])]
      .sort_values(["date", "symbol"]).head(10).to_string(index=False))

print("\n== recommendation buy 的日期/标的重叠（214 笔路径）==")
rec = store.query("SELECT ts, symbol, action, target_qty, ref_price FROM recommendation "
                  "WHERE action='buy'")
rdf = pd.DataFrame([dict(r) for r in rec])
rdf["date"] = rdf["ts"].str[:10]
print("buy 推荐:", len(rdf), " 覆盖日期:", rdf["date"].nunique(),
      " 唯一 symbol:", rdf["symbol"].nunique())
print("日期范围:", rdf["date"].min(), "->", rdf["date"].max())
print("每日 buy 数:", rdf.groupby("date").size().to_dict())
# 这些 (date,symbol) 是否在 prediction 里
pairs = set(zip(df["date"], df["symbol"]))
hit = sum(1 for _, r in rdf.iterrows() if (r["date"], r["symbol"]) in pairs)
print("recommendation (date,symbol) 能在 prediction 里找到的: %d / %d" % (hit, len(rdf)))
# 与预测日的交集
print("recommendation 日期 ∩ prediction 日期:",
      sorted(set(rdf["date"]) & set(dates)))
