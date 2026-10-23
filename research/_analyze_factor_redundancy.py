# -*- coding: utf-8 -*-
"""因子冗余度分析（第一性原理：SNR≈1% 时必须减少噪声维度）。

用 eval_ab 生成的面板（含模型全部列，0.24GB）——不必加载 2.7GB 全量特征缓存。

## 为什么用"逐日截面秩"算相关

树模型在截面上做比较：同一个特征在不同交易日之间的绝对水平差异（牛市 15 元 vs
熊市 8 元）对排序没有意义，有意义的是"当天排在谁前面"。所以衡量两因子是否
**提供同一信息**，正确口径是逐日 rank 后的相关，而不是全样本原始值相关。

## 输出

1. |ρ|>0.95 的近重复对（信息冗余）
2. 按家族聚合的平均冗余
3. "冗余且低 gain" 的特征 → 可裁剪候选（减少过拟合面）
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.data.sqlite_store import SqliteStore
from aiq.ml.registry import resolve_model_path

PANEL = Path(r"E:\aiq-portable\data\cache"
             r"\eval_panel_main_100d_h20_lb500_v1_2026-04-24_2026-09-16.pkl")
if not PANEL.exists():
    cands = sorted(Path(r"E:\aiq-portable\data\cache").glob("eval_panel_main_100d*.pkl"))
    PANEL = cands[-1] if cands else None
print(f"面板: {PANEL}")
df = joblib.load(PANEL) if str(PANEL).endswith(".pkl") else pd.read_pickle(PANEL)
if isinstance(df, dict):
    print("  面板是 dict，键:", list(df)[:8])
    df = next(v for v in df.values() if isinstance(v, pd.DataFrame))
print(f"  形状 {df.shape}")
print(f"  列示例: {list(df.columns)[:12]}")

# 取模型实际用的列
s = SqliteStore(Path(r"E:\aiq-portable\data\aiq.db"))
r = s.query_one("SELECT path FROM model_registry WHERE kind='lgb' AND profile='main' "
                "ORDER BY trained_at DESC LIMIT 1")
art = joblib.load(resolve_model_path(r["path"], r"E:\aiq-portable\data"))
cols = [c for c in art["cols"] if c in df.columns]
missing = [c for c in art["cols"] if c not in df.columns]
print(f"\n模型列 {len(art['cols'])}，面板里可用 {len(cols)}，缺 {len(missing)}: {missing[:8]}")

sub = df[["date"] + cols].copy() if "date" in df.columns else df[cols].copy()
for c in cols:
    sub[c] = pd.to_numeric(sub[c], errors="coerce").astype("float32")
n_before = len(sub)
sub = sub.dropna(thresh=max(10, len(cols) // 2))
print(f"  样本 {n_before:,} → {len(sub):,}（至少一半列非空）")

# 逐日截面秩
if "date" in sub.columns:
    ranks = sub.groupby("date")[cols].rank(pct=True)
else:
    ranks = sub[cols].rank(pct=True)
ranks = ranks.dropna(axis=1, how="all")
use = list(ranks.columns)

# 相关（用秩后，等价 Spearman）
C = ranks.corr(method="pearson")
C = C.fillna(0.0)

gain = np.asarray(art.get("lgb_model").feature_importances_, dtype=float) if \
    art.get("lgb_model") is not None else np.zeros(len(art["cols"]))
gmap = dict(zip(art["cols"], gain / max(gain.sum(), 1) * 100))

N = len(use)
print(f"\n== {N} 个因子的逐日截面秩相关")
pairs = []
for i in range(N):
    for j in range(i + 1, N):
        rho = float(C.iloc[i, j])
        if abs(rho) > 0.95:
            pairs.append((use[i], use[j], rho))
pairs.sort(key=lambda x: -abs(x[2]))
print(f"  |ρ|>0.95 的近重复对: {len(pairs)} / {N * (N - 1) // 2} 对"
      f"（{len(pairs) / max(N * (N - 1) // 2, 1):.1%}）")
for a, b, rho in pairs[:15]:
    print(f"    {rho:+.4f}  {a:22s} ~ {b:22s}  "
          f"gain {gmap.get(a, 0):.2f}% / {gmap.get(b, 0):.2f}%")

# 冗余度：每个特征与"比自己 gain 更高"的特征的最大相关
print("\n== 冗余且低 gain 的裁剪候选（与其最高 gain 相关对象 |ρ|>0.9，且自身 gain<1%）")
cand = []
for c in use:
    if gmap.get(c, 0) >= 1.0:
        continue
    best = (0.0, None)
    for d in use:
        if d == c or gmap.get(d, 0) <= gmap.get(c, 0):
            continue
        rho = abs(float(C.loc[c, d]))
        if rho > best[0]:
            best = (rho, d)
    if best[0] > 0.9:
        cand.append((c, gmap.get(c, 0), best[1], best[0]))
cand.sort(key=lambda x: -x[3])
print(f"  候选 {len(cand)} 个：")
for c, g, d, rho in cand[:20]:
    print(f"    {c:24s} gain {g:.2f}%  ~ {d:22s} |ρ|={rho:.3f}")
