import os, sys
os.environ.setdefault("AIQ_CONFIG", r"E:\aiq-portable\config\config.yaml")
os.environ.setdefault("AIQ_ENV", r"E:\aiq-portable\.env")
sys.path.insert(0, r"E:\ai-quant")
from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore
from aiq.ml import registry
from aiq.features.pipeline import feature_cache_path
from pathlib import Path
cfg = load_config()
print("data_dir:", cfg["paths"]["data_dir"])
store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
dv = registry.current_data_version()
print("current_data_version:", dv)
print("cache path:", feature_cache_path(str(cfg["paths"]["data_dir"]), dv), Path(feature_cache_path(str(cfg["paths"]["data_dir"]), dv)).exists())
print("\ndaily_bar data_version 分布:")
for r in store.query("SELECT data_version, COUNT(*) n, MIN(trade_date) a, MAX(trade_date) b FROM daily_bar GROUP BY data_version"):
    print("  ", dict(r))
print("\n最近 5 个交易日:")
for r in store.query("SELECT trade_date, COUNT(*) n FROM daily_bar GROUP BY trade_date ORDER BY trade_date DESC LIMIT 5"):
    print("  ", dict(r))
print("\nmodel_registry profile:")
for r in store.query("SELECT model_version, profile, status, train_end_date, trained_at FROM model_registry WHERE profile IS NOT NULL ORDER BY trained_at DESC LIMIT 12"):
    print("  ", dict(r))
