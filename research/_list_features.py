# -*- coding: utf-8 -*-
"""列出实际产出的因子列（跑一次小样本 compute_features 取列名）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import collections

from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore

cfg = load_config()
store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])

# 直接从已有特征缓存读列名（省去重算）
from aiq.features.pipeline import feature_cache_path
from aiq.ml.registry import current_data_version

_data_dir = Path(cfg["paths"]["data_dir"])
_cands = sorted(_data_dir.glob("cache/features_*.pkl"), key=lambda x: x.stat().st_mtime)
p = str(_cands[-1]) if _cands else "（无缓存）"
print("特征缓存:", p, "存在" if Path(p).exists() else "缺失")
if Path(p).exists():
    import pickle
    with open(p, "rb") as f:
        df = pickle.load(f)
    cols = [c for c in df.columns if c.startswith("f_")]
    print(f"f_* 列数: {len(cols)}  总行数: {len(df):,}")
    fam = collections.Counter("_".join(c.split("_")[:2]) for c in cols)
    print("\n== 因子族")
    for k, v in fam.most_common(40):
        print(f"  {k:16s} {v}")
    print("\n== 全部列名")
    print(" ".join(cols))
