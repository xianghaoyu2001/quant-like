# -*- coding: utf-8 -*-
"""诊断：新模型的特征增益分布 + 死特征/弱特征核查（只读）。

回答两个问题：
1. 标签二值化改按 (日,行业) 分组后，f_industry_code 还是不是第一特征？
   （审计 C 实测旧模型：中性化后仍是 30.11%/34.09%/31.44% gain = 第一名）
2. 有几个特征其实是"死"的（覆盖率不足/前缀写错/从未入模）？
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore
from aiq.ml import registry
from aiq.pipeline.stages.ml import latest_model_for
from aiq.profiles import profile_names

cfg = load_config()
data_dir = Path(cfg["paths"]["data_dir"])
store = SqliteStore(data_dir / cfg["paths"]["db_file"])
dv = registry.current_data_version()

# 审计 B/A 点名的可疑特征
SUSPECT = {
    "f_cu_mom_20": "铜动量 20 日（审计 B：硬编码行业名只命中 3/6，覆盖率 1.59% < 5% 门槛）",
    "f_cu_mom_60": "铜动量 60 日（同上）",
    "f_is_zt": "涨停标记（审计 B：前缀写错 → 走 50% 门槛，永世不入模）",
    "f_zt_cont": "连板数", "f_zt_open_times": "开板次数",
    "f_main_net": "主力净额（fund_flow 09-14 起双口径断裂 + 近期断供）",
    "f_main_net_ratio": "主力净额/成交额",
    "f_lhb_net": "龙虎榜净买",
    "f_pe_ttm": "PE_TTM（审计 B：实盘覆盖仅 55%）",
    "f_ps_ttm": "PS_TTM（审计 A：全表 NULL）",
    "f_ind_pb_pct": "行业 PB 分位",
    "f_ind_mom_20": "行业动量 20 日",
    "f_industry_code": "行业编码（categorical）",
}

for pf in profile_names(cfg):
    m = latest_model_for(store, None, pf)
    if not m:
        print(f"\n[{pf}] 无模型"); continue
    p = registry.resolve_model_path(m["path"], cfg["paths"]["data_dir"])
    import joblib
    art = joblib.load(p)
    model, cols = art["model"], art["cols"]
    try:
        gain = np.asarray(model.booster_.feature_importance(importance_type="gain"))
    except Exception:
        gain = np.asarray(getattr(model, "feature_importances_", []))
    if gain.size != len(cols):
        gain = np.asarray(getattr(model, "feature_importances_", np.zeros(len(cols))))
    tot = float(gain.sum()) or 1.0
    imp = pd.Series(gain / tot * 100.0, index=cols).sort_values(ascending=False)

    print(f"\n{'='*72}\n轨 {pf} 模型 {m['model_version']}  特征数 {len(cols)}\n{'='*72}")
    print("  Top 15 增益占比：")
    for k, v in imp.head(15).items():
        print(f"    {k:26s} {v:6.2f}%")
    print(f"  Top10 合计 {imp.head(10).sum():.1f}%   Top30 合计 {imp.head(30).sum():.1f}%")

    ind = imp.get("f_industry_code", np.nan)
    rank_ind = int((imp > ind).sum() + 1) if not np.isnan(ind) else None
    print(f"\n  ▶ f_industry_code: {ind:.2f}%  gain, 排名第 {rank_ind}")
    fam = {pre: imp[[c for c in imp.index if c.startswith(pre)]].sum()
           for pre in ("f_ind_", "f_mkt_", "f_cs_", "f_zt_", "f_lhb_", "f_main_net",
                       "f_flow", "f_cu_mom")}
    print("  特征族合计：" + "  ".join(f"{k}={v:.1f}%" for k, v in fam.items() if v > 0))

    print("\n  可疑特征在**模型列集**中的情况：")
    for f, why in SUSPECT.items():
        if f in cols:
            print(f"    ✓ {f:20s} {imp.get(f, 0):5.2f}%  （入模）")
        else:
            print(f"    ✗ {f:20s} 未入模 —— {why}")

print("\n\n== 特征覆盖率实测（缓存基础层，最近 60 个交易日）")
from aiq.features.pipeline import feature_cache_path
cache = Path(feature_cache_path(str(data_dir), dv))
if not cache.exists():
    import glob
    c = sorted(glob.glob(str(data_dir / "cache" / "features_*.pkl")))
    cache = Path(max(c, key=lambda x: Path(x).stat().st_mtime))
f = pd.read_pickle(cache)
f["date"] = f["date"].astype(str)
recent = f[f["date"] >= sorted(f["date"].unique())[-60]]
print(f"  缓存 {len(f):,} 行 → 近 60 日 {len(recent):,} 行")
for col in SUSPECT:
    if col in recent.columns:
        cov = float(recent[col].notna().mean())
        flag = "  ← 死特征" if cov < 0.05 else ("  ← 覆盖偏低" if cov < 0.8 else "")
        print(f"    {col:20s} 覆盖 {cov:6.1%}{flag}")
    else:
        print(f"    {col:20s} 不在缓存基础层（读取时合并）")
