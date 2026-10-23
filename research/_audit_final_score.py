# -*- coding: utf-8 -*-
"""查清 final_score 与 ml_score 脱钩的真正原因（动量混合 vs 分位量化）。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore

cfg = load_config()
s = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])

sig = cfg.get("signals", {})
print("== 动量混合配置")
for k in ("momentum_blend_weight", "bear_momentum_blend_weight",
          "neutral_momentum_blend_weight"):
    print(f"  {k:34s} = {sig.get(k)}")

cid = s.query_one("SELECT cycle_id FROM cycle_log ORDER BY rowid DESC LIMIT 1")["cycle_id"]
print(f"\n== 最近周期 {cid}")
for pf in ("main", "star"):
    rows = s.query(
        "SELECT symbol, ml_score, final_score, action, confidence FROM signal "
        "WHERE cycle_id=? AND profile=? AND ml_score IS NOT NULL", (cid, pf))
    if not rows:
        continue
    d = pd.DataFrame(rows)
    ml = pd.to_numeric(d["ml_score"], errors="coerce").to_numpy(float)
    fs = pd.to_numeric(d["final_score"], errors="coerce").to_numpy(float)
    ok = np.isfinite(ml) & np.isfinite(fs)
    ml, fs = ml[ok], fs[ok]
    print(f"\n  轨 {pf}: n={len(ml):,}")
    print(f"    final_score 唯一值个数 = {len(np.unique(np.round(fs, 6)))}")
    vals, cnts = np.unique(np.round(fs, 6), return_counts=True)
    print(f"    取值分布（前 8）: "
          + ", ".join(f"{v:+.4f}×{c}" for v, c in list(zip(vals, cnts))[:8]))
    print(f"    ml_score 唯一值个数   = {len(np.unique(np.round(ml, 6)))}")
    r_ml = pd.Series(ml).rank().to_numpy()
    r_fs = pd.Series(fs).rank().to_numpy()
    print(f"    Spearman(ml, final)  = {np.corrcoef(r_ml, r_fs)[0, 1]:+.4f}")
    # 分桶后看：每个 final 取值内部，ml 的离散程度
    print("    final 每个取值内部的 ml 分布（前 5 组）:")
    order = np.argsort(-fs)
    fs_s, ml_s = fs[order], ml[order]
    i = 0
    shown = 0
    while i < len(fs_s) and shown < 5:
        j = i
        while j < len(fs_s) and abs(fs_s[j] - fs_s[i]) < 1e-9:
            j += 1
        grp = ml_s[i:j]
        if j - i >= 5:
            print(f"      final={fs_s[i]:+.4f}  n={j - i:4d}  "
                  f"ml 范围 [{grp.min():.4f}, {grp.max():.4f}] "
                  f"std={grp.std():.4f}")
            shown += 1
        i = j
