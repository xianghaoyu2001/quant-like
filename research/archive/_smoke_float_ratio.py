# -*- coding: utf-8 -*-
"""float_ratio 真实数据冒烟测试：小样本实算，验证覆盖率与取值合理性。"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore
from aiq.features.extra_factors import _add_float_ratio, add_extra_factors

cfg = load_config()
store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])

# 取 8 只股票、最近 20 个交易日构造最小特征帧
syms = [r["symbol"] for r in store.query(
    "SELECT DISTINCT symbol FROM daily_bar WHERE trade_date>='2026-10-01' "
    "ORDER BY symbol LIMIT 8")]
dates = [r["trade_date"] for r in store.query(
    "SELECT DISTINCT trade_date FROM daily_bar WHERE trade_date>='2026-09-20' "
    "ORDER BY trade_date")]
frame = pd.DataFrame([{"symbol": s, "date": d} for s in syms for d in dates])
print(f"构造帧 {len(frame)} 行（{len(syms)} 只 × {len(dates)} 日），date dtype={frame['date'].dtype}")

out = _add_float_ratio(frame.copy(), store)
print(f"新增列: {[c for c in out.columns if c.startswith('f_')]}")
if "f_float_ratio" in out.columns:
    r = out["f_float_ratio"]
    print(f"非空 {r.notna().sum()}/{len(r)} = {r.notna().mean():.1%}")
    print(f"分布 p10/50/90 = {r.quantile(0.1):.3f}/{r.quantile(0.5):.3f}/{r.quantile(0.9):.3f}")
    print("\n前 10 行样本:")
    print(out[["symbol", "date", "f_float_ratio"]].head(10).to_string(index=False))

print("\n== 关闭时行为（extra_factors 未配置）必须原样返回")
same = add_extra_factors(frame.copy(), {"ml": {}}, store)
print(f"列数 {frame.shape[1]} -> {same.shape[1]}（应相同）  "
      f"{'OK' if same.shape[1] == frame.shape[1] else 'FAIL'}")

print("\n== 开启时经 add_extra_factors 生效")
on = add_extra_factors(frame.copy(), {"ml": {"extra_factors": ["float_ratio"]}}, store)
print(f"列数 {frame.shape[1]} -> {on.shape[1]}（应 +1）  "
      f"{'OK' if on.shape[1] == frame.shape[1] + 1 else 'FAIL'}")
