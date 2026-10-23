# -*- coding: utf-8 -*-
"""用**真实特征行**验证新模型能否 predict（不是 NaN 哑数据）。

背景：哑数据会因 f_industry_code 全 NaN 被 pandas 推成 float64，触发
"categorical_feature do not match"。真实推理走的是完整特征帧，dtype 正常。
本脚本用 eval 面板（生产口径特征）取真实行，逐模型 predict，
并额外做一次"整列 dtype"比对，确认推理路径不会因类别列 dtype 失败。
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.data.sqlite_store import SqliteStore
from aiq.ml.registry import resolve_model_path

s = SqliteStore(Path(r"E:\ai-portable\data\aiq.db"))
CACHE = Path(r"E:\aiq-portable\data\cache")

for pf, glob_pat in (("main", "eval_panel_main_100d*.pkl"),
                     ("star", "eval_panel_star_100d*.pkl")):
    cands = sorted(CACHE.glob(glob_pat))
    if not cands:
        print(f"轨 {pf}: 无面板")
        continue
    d = joblib.load(cands[-1])
    panel = d["frame"] if isinstance(d, dict) else d
    row = s.query_one("SELECT model_version, path FROM model_registry WHERE kind='lgb' "
                      "AND regime IS NULL AND profile IS ? ORDER BY trained_at DESC LIMIT 1", (pf,))
    art = joblib.load(resolve_model_path(row["path"], r"E:\ai-portable\data"))
    cols = list(art["cols"])
    model = art.get("lgb_model") or art.get("model")
    missing = [c for c in cols if c not in panel.columns]
    print(f"\n===== 轨 {pf}  模型 {row['model_version']}")
    print(f"  面板 {len(panel):,} 行；模型 {len(cols)} 列；面板缺列 {len(missing)}: {missing[:6]}")
    if missing:
        print("  ✗ 推理路径会缺列（生产特征帧必须含这些列）")
        continue
    sub = panel[cols].head(400).copy()
    # 生产推理帧来自 compute_features；这里直接用面板原样 dtype
    print(f"  f_industry_code dtype = {sub['f_industry_code'].dtype}"
          f"  唯一值 {sub['f_industry_code'].nunique()}  NaN {int(sub['f_industry_code'].isna().sum())}")
    try:
        pr = model.predict(sub)
        print(f"  ✓ predict OK  输出形状 {np.asarray(pr).shape}  "
              f"范围 [{float(np.min(pr)):.4f}, {float(np.max(pr)):.4f}]")
    except Exception as e:  # noqa: BLE001
        print(f"  ✗ predict 失败: {type(e).__name__}: {e}")
        # 尝试把类别列转为 int
        try:
            sub2 = sub.copy()
            sub2["f_industry_code"] = sub2["f_industry_code"].fillna(-1).astype(int)
            pr = model.predict(sub2)
            print(f"  → 转 int 后 OK: {np.asarray(pr).shape}  "
                  f"（说明生产路径需要保证该列是整数型）")
        except Exception as e2:  # noqa: BLE001
            print(f"  → 转 int 仍失败: {e2}")
