# -*- coding: utf-8 -*-
"""审计 C-4：lightgbm 4.7 sklearn API 签名与早停语义核查（不训练）。"""
from __future__ import annotations

import inspect

import lightgbm as lgb
import numpy as np
import pandas as pd

print("lightgbm", lgb.__version__)
for cls in (lgb.LGBMClassifier, lgb.LGBMRegressor, lgb.LGBMRanker):
    sig = inspect.signature(cls.fit)
    names = list(sig.parameters)
    print(f"\n{cls.__name__}.fit 参数 ({len(names)}):")
    print("  ", names)
    print("  含 eval_X:", "eval_X" in names, " 含 eval_y:", "eval_y" in names)

print("\n--- early_stopping 签名 ---")
print(inspect.signature(lgb.early_stopping))

# 用极小数据确认 eval_X/eval_y 路径可用 + metric="None" 是否能被接受
rng = np.random.default_rng(0)
X = pd.DataFrame(rng.normal(size=(600, 5)).astype("float32"), columns=list("abcde"))
y = (X["a"] + rng.normal(scale=0.3, size=600) > 0).astype(int)
va = X.iloc[400:]
yv = y.iloc[400:]
yt = y.iloc[:400]
Xt = X.iloc[:400]
dates = np.array([f"d{i//100}" for i in range(len(va))])


def _ic(y_true, y_pred):
    from scipy.stats import spearmanr
    return "rank_ic", float(spearmanr(y_pred, y_true).statistic), True


try:
    m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, verbose=-1,
                           metric="None", min_child_samples=20, num_leaves=8)
    m.fit(Xt, yt, eval_X=va, eval_y=yv, eval_metric=_ic,
          callbacks=[lgb.early_stopping(20, first_metric_only=True, verbose=False)])
    print(f"\n✓ eval_X/eval_y 路径可用；best_iteration_={m.best_iteration_}")
except Exception as e:
    print(f"\n✗ eval_X/eval_y 失败: {type(e).__name__}: {e}")

try:
    m2 = lgb.LGBMClassifier(n_estimators=50, verbose=-1, metric="None")
    m2.fit(Xt, yt, eval_set=[(va, yv)], eval_metric=_ic,
           callbacks=[lgb.early_stopping(20, first_metric_only=True, verbose=False)])
    print(f"✓ metric='None' + eval_set 路径可用；best_iteration_={m2.best_iteration_}")
    print(f"  使用的 eval 指标名: {m2.evals_result_.keys() if hasattr(m2,'evals_result_') else 'n/a'}")
except Exception as e:
    print(f"✗ metric='None' 失败: {type(e).__name__}: {e}")

# 关键语义确认：metric="None" 时，早停只看自定义 metric？
print("\n--- metric='None' 是否抑制默认 binary_logloss ---")
print("  params['metric'] =", m.booster_.params.get("metric"))
print("  n_estimators_（实际建树） =", getattr(m, "n_estimators_", "n/a"))

# 确认 predict_proba 存在 & 概率分布
print("\n--- LGBMClassifier.predict (binary) 返回什么 ---")
p = m.predict(va)
print("  predict() 唯一值:", np.unique(p)[:5], " dtype:", p.dtype)
pp = m.predict_proba(va)[:, 1]
print("  predict_proba[:,1] std =", round(float(pp.std()), 5))
