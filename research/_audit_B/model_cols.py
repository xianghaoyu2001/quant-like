# -*- coding: utf-8 -*-
"""审计用：读取生产 active 模型 artifact 的列集/filler/行业映射（只读 joblib）。"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import joblib

DB = "E:/aiq-portable/data/aiq.db"
MODELS = Path("E:/aiq-portable/data/models")

con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
con.row_factory = sqlite3.Row
cols = [d[0] for d in con.execute("SELECT * FROM model_registry LIMIT 1").description]
print("model_registry 列:", cols)
rows = [dict(r) for r in con.execute("SELECT * FROM model_registry ORDER BY rowid DESC")]
con.close()
print("\n最近 10 个注册模型:")
for r in rows[:10]:
    print("  ", {k: r.get(k) for k in ("model_version", "kind", "regime", "is_active",
                                       "created", "trained_at", "ic_valid", "auc_valid",
                                       "n_features", "path") if k in r})

act = [r for r in rows if r.get("is_active")]
print("\nactive:", [
    {k: r.get(k) for k in ("model_version", "kind", "regime", "path")} for r in act])

if not act:
    act = rows[:1]
for r in act[:3]:
    p = Path(r["path"])
    if not p.exists():
        p = MODELS / Path(r["path"]).name
    print("\n--- artifact", p, "exists:", p.exists())
    if not p.exists():
        continue
    art = joblib.load(p)
    c = list(art.get("cols") or [])
    print("  cols", len(c), " n_seeds", art.get("n_seeds"),
          " engine", art.get("engine"), " fit_labels", art.get("fit_labels"))
    print("  前 30:", c[:30])
    print("  f_mkt_*:", [x for x in c if x.startswith("f_mkt_")])
    print("  f_change/turnover_today:", [x for x in c if "today" in x])
    print("  f_cu_mom:", [x for x in c if x.startswith("f_cu_")])
    print("  f_zt/f_lhb:", [x for x in c if x.startswith(("f_zt_", "f_lhb_"))])
    print("  f_ind_*:", [x for x in c if x.startswith("f_ind_")])
    print("  f_cs_*:", [x for x in c if x.startswith("f_cs_")])
    print("  VAL/PE:", [x for x in c if x.startswith(("f_pe", "f_pb", "f_ps", "f_turnover",
                                                     "f_market_cap"))])
    print("  FUND:", [x for x in c if x in ("f_roe", "f_net_profit_yoy",
                                            "f_revenue_yoy", "f_dividend_yield")])
    fill = art.get("fillers") or {}
    nz = {k: v for k, v in fill.items() if abs(v) > 1e-9}
    print("  fillers", len(fill), " 非零填充", len(nz), list(nz.items())[:8])
    print("  cat_cols", art.get("cat_cols"), " cat_categories尺寸",
          {k: len(v) for k, v in (art.get("cat_categories") or {}).items()})
    im = art.get("industry_map") or {}
    print("  artifact industry_map 条目", len(im),
          " 行业数", len(set(im.values())) if im else 0)
    print("  metrics", json.dumps({k: v for k, v in (art.get("metrics") or {}).items()
                                   if isinstance(v, (int, float, str))}, ensure_ascii=False)[:400])
