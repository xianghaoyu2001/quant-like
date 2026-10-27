# -*- coding: utf-8 -*-
"""权威核对：候选因子是否真的在模型的 107 列里（而不是源码里出现过）。"""
import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.data.sqlite_store import SqliteStore
from aiq.ml.registry import resolve_model_path

s = SqliteStore(Path(r"E:\aiq-portable\data\aiq.db"))
r = s.query_one("SELECT path FROM model_registry WHERE kind='lgb' AND profile='main' "
                "ORDER BY trained_at DESC LIMIT 1")
art = joblib.load(resolve_model_path(r["path"], r"E:\aiq-portable\data"))
cols = list(art["cols"]) if isinstance(art, dict) and "cols" in art else []
print(f"模型特征数: {len(cols)}")

CAND = {
    "股息率 dividend_yield": ["div", "dividend"],
    "净利润同比 net_profit_yoy": ["net_profit", "profit_yoy"],
    "总市值 total_cap": ["total_cap", "total_mv"],
    "流通市值": ["market_cap"],
    "跌停/涨停距离": ["limit"],
    "停牌": ["susp"],
    "龙虎榜": ["lhb"],
    "买卖分解": ["buy_amt", "sell_amt", "buy", "sell"],
    "换手": ["turnover"],
    "pb/pe/ps": ["pb", "pe", "ps_"],
    "roe/成长": ["roe", "revenue"],
    "行业": ["ind_"],
    "市场状态": ["mkt_"],
    "情绪": ["sent", "news"],
}
print("\n候选因子族 → 命中列")
for name, keys in CAND.items():
    hits = [c for c in cols if any(k in c.lower() for k in keys)]
    print(f"  {name:26s} {'✅ ' + ','.join(hits[:6]) if hits else '❌ 完全不在模型里'}")

print("\n== 全部 107 列")
for i in range(0, len(cols), 6):
    print("   " + " ".join(f"{c:22s}" for c in cols[i:i + 6]))
