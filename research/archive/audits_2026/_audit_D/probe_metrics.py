import os, sys, json
os.environ.setdefault("AIQ_CONFIG", r"E:\aiq-portable\config\config.yaml")
sys.path.insert(0, r"E:\ai-quant")
from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore
from aiq.ml import registry
from pathlib import Path
cfg = load_config(); store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
for r in store.query("SELECT model_version, profile, metrics_json, train_end_date FROM model_registry WHERE profile IS NOT NULL ORDER BY trained_at DESC LIMIT 4"):
    print("==", r["model_version"], r["train_end_date"])
    m = json.loads(r["metrics_json"] or "{}")
    for k, v in m.items():
        print("     %-26s %s" % (k, str(v)[:160]))
    print()
