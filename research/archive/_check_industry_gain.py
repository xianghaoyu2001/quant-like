# -*- coding: utf-8 -*-
"""验证行业编码正则化是否在新模型里生效（对比前次实验的实测数字）。

历史实测（2026-10-23 记忆化实验，main 轨 3.14M 行、同测试窗）：
  A 基线（cat_smooth 默认 10）        → f_industry_code gain 占 40.1%，IC 0.1166
  B cat_smooth=200                    → 29.7%，IC 0.1221
  C cat_smooth=100 + max_cat_thresh=8 → 25.0%，IC 0.1239
现在生产配置用的是 C。本脚本读新模型的 gain 分布，确认是否落在 ~25% 区间。
"""
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.data.sqlite_store import SqliteStore
from aiq.ml.registry import resolve_model_path

s = SqliteStore(Path(r"E:\aiq-portable\data\aiq.db"))
mv = sys.argv[1] if len(sys.argv) > 1 else "lgb_20261023_183246_main"
r = s.query_one("SELECT path, params_json FROM model_registry WHERE model_version=?", (mv,))
if not r:
    print(f"{mv} 不存在")
    sys.exit(1)
p = resolve_model_path(r["path"], r"E:\aiq-portable\data")
art = joblib.load(p)
print(f"模型 {mv}\n  文件 {p}")

cols = list(art["cols"])
model = art.get("lgb_model") or art.get("model")
imp = np.asarray(model.feature_importances_, dtype=float)   # gain
names = list(model.feature_name()) if hasattr(model, "feature_name") else cols
tot = imp.sum()
order = np.argsort(imp)[::-1]
print(f"  特征数 {len(names)}  gain 总量 {tot:.0f}\n")

print("== gain 前 12")
for i in order[:12]:
    print(f"  {names[i]:24s} {imp[i] / tot * 100:6.2f}%")

ind = sum(imp[i] for i, n in enumerate(names) if n == "f_industry_code") / tot * 100
print(f"\n  f_industry_code 占比: {ind:.2f}%")
print("  参考：A 基线 40.10% / B(200) 29.70% / C(100+8) 25.00%")
if ind < 30:
    print("  → 正则化生效（落在 C 的预期区间）")
elif ind < 38:
    print("  → 部分生效")
else:
    print("  → 未生效，检查 lgb_params 是否真的传进去了")

# 分组汇总
fam: dict[str, float] = {}
for i, n in enumerate(names):
    k = "_".join(n.split("_")[:2])
    fam[k] = fam.get(k, 0.0) + imp[i]
print("\n== 因子族 gain 占比（前 12）")
for k, v in sorted(fam.items(), key=lambda x: -x[1])[:12]:
    print(f"  {k:16s} {v / tot * 100:6.2f}%")

print("\n== 参数确认（cat 正则化是否在 params 里）")
import json
try:
    pj = json.loads(r["params_json"]) if r["params_json"] else {}
except Exception:  # noqa: BLE001
    pj = {}
for k in ("cat_smooth", "max_cat_threshold", "min_data_per_group",
          "learning_rate", "num_leaves", "lambda_l1", "lambda_l2",
          "early_stopping_rounds", "n_estimators"):
    print(f"  {k:24s} = {pj.get(k)}")
