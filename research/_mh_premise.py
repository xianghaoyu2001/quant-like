"""多周期集成的前提检验：不同 horizon 的预测是否**误差去相关**？

集成（rank 平均）能降低方差的前提是各成员**预测相关性 < 1**。
如果 h=5 与 h=20 的预测几乎一样，平均就没有信息增益。

本脚本在评估面板上算各 horizon 模型的预测秩相关，并对比各自的 IC 与集成 IC。
"""
import sys, joblib, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
sys.path.insert(0, r"E:\ai-quant")
from aiq.data.sqlite_store import SqliteStore
from aiq.ml.lgb_model import predict as lgb_predict
from aiq.ml.registry import resolve_model_path
DATA = Path(r"E:\aiq-portable\data")
s = SqliteStore(DATA / "aiq.db")
# 该 track 下所有 horizon 成员
rows = s.query("SELECT model_version, path, metrics_json FROM model_registry WHERE kind='lgb' AND profile='star' AND model_version LIKE '%_h%' ORDER BY trained_at DESC")
print(f"多周期成员 {len(rows)} 个:")
for r in rows:
    m = joblib.load(resolve_model_path(r["path"], DATA)).get("metrics") or {}
    print(f"  {r['model_version']}")
p = sorted((DATA/"cache").glob("eval_panel_star_100d*.pkl"))[-1]
fr = joblib.load(p)["frame"]
preds = {}
for r in rows:
    try:
        preds[r["model_version"]] = np.asarray(lgb_predict(r["path"], fr), dtype=float)
    except Exception as e:
        print(f"  {r['model_version']} predict 失败: {e}")
if len(preds) >= 2:
    keys = list(preds)
    print("\n预测秩相关矩阵:")
    print(" " * 30 + "".join(f"{k[-4:]:>10s}" for k in keys))
    for a in keys:
        line = f"  {a:28s}"
        for b in keys:
            rho = pd.Series(preds[a]).rank().corr(pd.Series(preds[b]).rank())
            line += f"{rho:>10.4f}"
        print(line)
