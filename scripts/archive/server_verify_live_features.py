# -*- coding: utf-8 -*-
"""在服务器上验证实盘特征路径：compute_features → add_extra_factors。

**为什么要在服务器上跑**：生产机只有 16GB，加 cap_rep 后会卡死（实测 dry-run
6 分钟无输出、只剩 3.2GB 空闲）。服务器 251GB 才能验证"逻辑对不对"。
本机容量不足是**部署问题**，逻辑验证不该被它卡住。

验证三件事：
1. `add_extra_factors` 在真实特征帧上真的产出 `f_cap_log_rep`
2. 覆盖率（10 月估值断供后还能有多少）
3. 耗时（必须远小于一个周期）
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = str(Path(__file__).resolve().parent)
sys.path.insert(0, ROOT)

from aiq.config import load_config                       # noqa: E402
from aiq.data.sqlite_store import SqliteStore            # noqa: E402
from aiq.features.pipeline import compute_features       # noqa: E402
from aiq.features.extra_factors import add_extra_factors  # noqa: E402
from aiq.ml.registry import current_data_version          # noqa: E402
from aiq.data.point_in_time import PointInTimeView        # noqa: E402

cfg = load_config()
store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])

# 取最近交易日为 asof
mx = store.query_one("SELECT MAX(trade_date) AS m FROM daily_bar")["m"]
asof = pd.Timestamp(f"{mx} 15:00")
print(f"asof={asof}  data_version={current_data_version()}")

# 取一部分股票（模拟实盘 3,876 只的 1/4，够验证逻辑；内存友好）
syms = [r["symbol"] for r in store.query(
    "SELECT DISTINCT symbol FROM daily_bar WHERE trade_date=? ORDER BY symbol LIMIT 1200",
    (mx,))]
print(f"股票数 {len(syms)}")

view = PointInTimeView(store, asof, current_data_version())
t0 = time.time()
feats = compute_features(asof, view, syms, cfg["ml"].get("feature_version", "v1"))
t1 = time.time()
print(f"compute_features: {len(feats):,} 行 × {len(feats.columns)} 列  {t1 - t0:.1f}s")

cf = dict(cfg)
cf.setdefault("ml", {})["extra_factors"] = ["cap_log_rep"]
t2 = time.time()
out = add_extra_factors(feats.copy(), cf, store)
t3 = time.time()
print(f"add_extra_factors: {t3 - t2:.1f}s")
if "f_cap_log_rep" in out.columns:
    v = pd.to_numeric(out["f_cap_log_rep"], errors="coerce")
    q = v.quantile([0.1, 0.5, 0.9]).to_numpy()
    print(f"  ✓ f_cap_log_rep 覆盖率 {v.notna().mean():.1%}  "
          f"p10/50/90 = {q[0]:.2f}/{q[1]:.2f}/{q[2]:.2f}  "
          f"(市值 {np.exp(q[0]) / 1e8:.1f}亿 / {np.exp(q[1]) / 1e8:.1f}亿 / "
          f"{np.exp(q[2]) / 1e8:.0f}亿)")
else:
    print("  ✗ 未产出 f_cap_log_rep")
print(f"\n实盘单周期增量成本 ≈ {t3 - t2:.1f}s（周期总时长约 11 分钟）")
