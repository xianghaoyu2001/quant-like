# -*- coding: utf-8 -*-
"""三个候选因子的数据覆盖率 + 特征缓存指纹机制确认。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore

cfg = load_config()
store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])

print("== fundamental 候选字段覆盖率")
for c in ("dividend_yield", "net_profit_yoy", "total_cap", "market_cap", "roe",
          "revenue_yoy", "pe", "pb", "turnover_rate"):
    r = store.query_one(
        f'SELECT COUNT(*) n, SUM(CASE WHEN "{c}" IS NOT NULL THEN 1 ELSE 0 END) nn '
        f"FROM fundamental")
    cov = (r["nn"] or 0) / r["n"] * 100 if r["n"] else 0
    print(f"  {c:18s} {cov:6.2f}%   n={r['n']:,}")

print("\n== 最近 60 个交易日的覆盖率（近期是否还在更新）")
for c in ("dividend_yield", "net_profit_yoy", "total_cap"):
    r = store.query_one(
        f'SELECT COUNT(*) n, SUM(CASE WHEN "{c}" IS NOT NULL THEN 1 ELSE 0 END) nn '
        f"FROM fundamental WHERE report_date >= '2025-06-01'")
    cov = (r["nn"] or 0) / r["n"] * 100 if r["n"] else 0
    print(f"  {c:18s} {cov:6.2f}%   n={r['n']:,}（2025-06 之后报告期）")

print("\n== 流通比例可行性（float_cap / total_cap）")
r = store.query_one(
    "SELECT COUNT(*) n FROM daily_valuation v JOIN fundamental f "
    "ON v.symbol=f.symbol AND v.trade_date=f.report_date "
    "WHERE v.market_cap IS NOT NULL AND f.total_cap IS NOT NULL AND f.total_cap>0")
print(f"  同 (symbol, report_date) 可配对行数: {r['n']:,}")
r2 = store.query_one(
    "SELECT COUNT(*) n FROM fundamental WHERE total_cap IS NOT NULL AND total_cap>0")
print(f"  fundamental.total_cap 非空: {r2['n']:,}")
r3 = store.query_one("SELECT COUNT(*) n FROM daily_valuation WHERE market_cap IS NOT NULL")
print(f"  daily_valuation.market_cap 非空: {r3['n']:,}")

print("\n== 缓存指纹机制")
from aiq.features.pipeline import feature_cache_path
import inspect
src = inspect.getsource(feature_cache_path)
print(src)
