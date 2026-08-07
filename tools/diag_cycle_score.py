"""一次性诊断：便携版库 + 新模型复刻周期打分，对比 605599/301668 分位与全市场分布。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from aiq.ml import lgb_model, registry

store_db = "E:/aiq-portable/data/aiq.db"
dv = "v1"

import sqlite3
c = sqlite3.connect(f"file:{store_db}?mode=ro&immutable=1", uri=True)
sym_rows = c.execute("SELECT symbol FROM instrument WHERE status='active'").fetchall()
bars: dict[str, pd.DataFrame] = {}
for (s,) in sym_rows:
    rows = c.execute("SELECT * FROM daily_bar WHERE symbol=? AND data_version=? ORDER BY trade_date", (s, dv)).fetchall()
    if len(rows) < 100:
        continue
    df = pd.DataFrame(rows, columns=[x[1] for x in c.execute("PRAGMA table_info(daily_bar)")])
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    bars[s] = df
print(f"bars: {len(bars)} 只")

fund: dict[str, pd.DataFrame] = {}
for s in bars:
    f = pd.DataFrame(c.execute("SELECT * FROM fundamental WHERE symbol=? AND data_version=?", (s, dv)).fetchall(), columns=[x[1] for x in c.execute("PRAGMA table_info(fundamental)")])
    if not f.empty:
        fund[s] = f
idx = pd.DataFrame(c.execute("SELECT * FROM daily_bar WHERE symbol='000300' AND data_version=? ORDER BY trade_date", (dv,)).fetchall(),
                  columns=[x[1] for x in c.execute("PRAGMA table_info(daily_bar)")])
idx["trade_date"] = pd.to_datetime(idx["trade_date"])
c.close()

from aiq.data.industry import load_industry_map
from aiq.features.pipeline import (build_market_state, compute_features_bulk,
                                   load_sentiment_by_date)
# 情绪从便携版库读
class _S:
    def __init__(self, db): self.c = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
    def query(self, q, p=()):
        return [dict(zip([x[0] for x in self.c.execute(q, p).description], r)) for r in self.c.execute(q, p).fetchall()]
s2 = _S(store_db)
sent = load_sentiment_by_date(s2)
ms = build_market_state(idx, bars_by_symbol=bars, sentiment_by_date=sent)
feat = compute_features_bulk(bars, fund, "diag", index_bars=idx, industry_map=load_industry_map(s2), sentiment_by_date=sent, market_state_by_date=ms)
print(f"特征: {len(feat)} 行, 最新日 {feat['date'].max()}")

last = feat["date"].max()
day = feat[feat["date"] == last].copy()
mr = registry.latest_model_path("lgb") if hasattr(registry, "latest_model_path") else None
row = {"model_version": "lgb_20260804_193622"}
from aiq.ml import registry as R
mp = R.resolve_model_path("models/lgb_lgb_20260804_193622.joblib", "E:/aiq-portable/data")
day["pred"] = lgb_model.predict(mp, day).values
day["pct"] = day["pred"].rank(pct=True)
print(f"预测 {len(day)} 只")
print(f"pred 分布: min={day['pred'].min():.3f} p25={day['pred'].quantile(.25):.3f} median={day['pred'].median():.3f} p75={day['pred'].quantile(.75):.3f} max={day['pred'].max():.3f}")
print(f"pred>0.15 的股票数: {(day['pred']>0.15).sum()}")
print(f"pred>0 的股票数: {(day['pred']>0).sum()}")
for sym in ["605599", "301668", "605566"]:
    r = day[day["symbol"] == sym]
    if not r.empty:
        print(f"  {sym}: pred={r.iloc[0]['pred']:.4f} 分位={r.iloc[0]['pct']*100:.1f}%")
    else:
        print(f"  {sym}: 不在当日池")
