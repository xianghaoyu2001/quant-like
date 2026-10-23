# -*- coding: utf-8 -*-
"""科创 vs 主板：样本量、过拟合缺口、以及"数据是否太少"的诊断。

三个指标：
1. 样本量：行数 / 独立时间块（20 日重叠 → 5 年只有约 62 个独立观测）
2. 过拟合缺口：train IC vs valid IC vs test IC（IC 掉多少）
3. 有效自由度：特征数 / 独立观测数（越大越容易过拟合）
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.data.sqlite_store import SqliteStore

s = SqliteStore(Path(r"E:\aiq-portable\data\aiq.db"))
rows = s.query(
    "SELECT model_version, profile, metrics_json, train_end_date, trained_at "
    "FROM model_registry WHERE kind='lgb' AND regime IS NULL AND profile IS NOT NULL "
    "AND status!='retired' ORDER BY trained_at DESC")
seen = set()
print(f"{'轨':6s}{'模型':26s}{'ic_train':>9s}{'ic_valid':>9s}{'ic_test':>9s}"
      f"{'缺口':>8s}{'前值':>9s}")
print("-" * 76)
for r in rows:
    pf = r["profile"]
    if pf in seen:
        continue
    seen.add(pf)
    m = json.loads(r["metrics_json"] or "{}")
    tr, va, te = m.get("ic_train"), m.get("ic_valid"), m.get("ic_test")
    gap = (tr - te) if (tr is not None and te is not None) else None
    print(f"{pf:6s}{r['model_version']:26s}"
          f"{(f'{tr:.4f}' if tr is not None else '-'):>9s}"
          f"{(f'{va:.4f}' if va is not None else '-'):>9s}"
          f"{(f'{te:.4f}' if te is not None else '-'):>9s}"
          f"{(f'{gap:+.4f}' if gap is not None else '-'):>9s}"
          f"{(f'{m.get('ic_valid_prev', 0):.4f}' if m.get('ic_valid_prev') else '-'):>9s}")

print("\n== 样本量（来自各轨最新模型 metrics）")
for r in s.query(
        "SELECT profile, metrics_json FROM model_registry WHERE kind='lgb' "
        "AND regime IS NULL AND profile IS NOT NULL AND status!='retired' "
        "ORDER BY trained_at DESC"):
    m = json.loads(r["metrics_json"] or "{}")
    if r["profile"] in seen:
        seen.discard(r["profile"])
        n_tr = m.get("n_train") or m.get("train_rows")
        n_feat = m.get("n_features")
        days = m.get("train_days") or m.get("n_train_days")
        print(f"  {r['profile']:6s} 训练行={n_tr}  特征={n_feat}  "
              f"训练日数={days}  测试日数={m.get('test_days')}")

print("\n== 关键比值（越大人越容易过拟合）")
for r in s.query(
        "SELECT profile, metrics_json FROM model_registry WHERE kind='lgb' "
        "AND regime IS NULL AND profile IS NOT NULL AND status!='retired' "
        "ORDER BY trained_at DESC"):
    m = json.loads(r["metrics_json"] or "{}")
    pf = r["profile"]
    if pf not in seen:
        continue
    seen.discard(pf)
    n_feat = m.get("n_features")
    days = m.get("train_days") or m.get("n_train_days")
    n_tr = m.get("n_train") or m.get("train_rows")
    if n_feat and days:
        # 独立时间块 ≈ 训练日数 / 20（重叠标签）
        indep = float(days) / 20.0
        print(f"  {pf:6s} 独立时间块≈{indep:.1f}  特征数={n_feat}  "
              f"最大理论可学自由度≈{indep:.0f}  "
              f"（每块可支撑 {indep / max(n_feat, 1):.2f} 个特征）")
