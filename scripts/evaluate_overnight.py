# -*- coding: utf-8 -*-
"""模型门禁评估：最新训练模型 vs #7 基线，输出 JSON 结论供夜间迭代决策。"""
import json
import sqlite3
import sys

DB = "D:/ai-quant-data/aiq.db"
BASELINE = "lgb_20260823_014535"  # #7 基线：IC 0.111 / ICIR 0.769
# 达标线：不低于基线 70%（IC>=0.08 且 ICIR>=0.55 且 AUC>=0.60）
GATE = {"ic": 0.08, "icir": 0.55, "auc": 0.60}

c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
c.row_factory = sqlite3.Row


def get_metrics(ver: str) -> dict:
    r = c.execute("SELECT metrics_json FROM model_registry WHERE model_version=?",
                  (ver,)).fetchone()
    if not r:
        return {}
    m = json.loads(r[0] or "{}")
    return {"ic": m.get("ic_valid"), "icir": m.get("icir_valid"),
            "auc": m.get("auc_y_buy"), "best_iter": m.get("best_iteration"),
            "degenerate": m.get("degenerate"), "n_seeds": m.get("n_seeds"),
            "trained_at": m.get("train_end_date")}


base = get_metrics(BASELINE)
# 最新训练模型（排除基线本身）
r = c.execute("""
    SELECT model_version, trained_at FROM model_registry
    WHERE kind='lgb' AND model_version != ?
      AND regime IS NULL
    ORDER BY trained_at DESC LIMIT 1""", (BASELINE,)).fetchone()
if not r:
    print(json.dumps({"status": "no_new_model", "baseline": base}))
    sys.exit(0)
new_ver = r["model_version"]
new = get_metrics(new_ver)

result = {"status": "ok", "new_version": new_ver, "new": new, "baseline": base}
fails = []
for k, thr in GATE.items():
    v, b = new.get(k), base.get(k)
    if v is None:
        fails.append(f"{k}=None")
    elif v < thr:
        fails.append(f"{k}={v:.4f}<{thr}")
    if v is not None and b:
        result[f"{k}_vs_base"] = round(v - b, 4)
result["gate"] = "PASS" if not fails else "FAIL"
result["fails"] = fails
# 归因辅助：IC 掉幅（决定迭代方向）
if new.get("ic") is not None and base.get("ic"):
    result["ic_drop_pct"] = round((base["ic"] - new["ic"]) / base["ic"], 3)
print(json.dumps(result, ensure_ascii=False, indent=1))
