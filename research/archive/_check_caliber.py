# -*- coding: utf-8 -*-
"""核对四个模型的训练口径：是"全窗口 refit（含评估窗，样本内）"还是"排除 test（诚实 OOS）"。

这一步决定 A/B 结论能不能用：如果旧模型是全窗口 refit，它在评估窗口上是**样本内**，
"A_WINS 旧模型"就只是"样本内 > 样本外"的必然结果，不能据此回滚。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.data.sqlite_store import SqliteStore

s = SqliteStore(Path(r"E:\aiq-portable\data\aiq.db"))
MVS = ("20261023_053247_main", "20261023_040631_star",
       "lgb_20261023_183246_main", "lgb_20261023_170902_star")
for mv in MVS:
    r = s.query_one("SELECT metrics_json,train_end_date FROM model_registry "
                    "WHERE model_version=?", (mv,))
    if not r:
        print(f"{mv}  不存在")
        continue
    m = json.loads(r["metrics_json"] or "{}")
    print(f"{mv}")
    print(f"   registry.train_end  = {r['train_end_date']}")
    print(f"   deployed_from       = {m.get('deployed_from')}")
    print(f"   refit               = {m.get('refit')}   "
          f"refit_excludes_test = {m.get('refit_excludes_test')}")
    print(f"   metrics_source      = {m.get('metrics_source')}")
    print(f"   metrics_window      = {m.get('metrics_window')}")
    print(f"   ic_test             = {m.get('ic_test')}   "
          f"test_days = {m.get('test_days')}   n_features = {m.get('n_features')}")
    print()
