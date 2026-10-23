import os, sys, json
os.environ.setdefault("AIQ_CONFIG", r"E:\aiq-portable\config\config.yaml")
sys.path.insert(0, r"E:\ai-quant")
from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore
from pathlib import Path
cfg = load_config(); store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
for r in store.query("SELECT model_version, kind, path, train_end_date, status, profile FROM model_registry ORDER BY trained_at DESC LIMIT 6"):
    print(dict(r))
print()
print("profiles:")
from aiq.profiles import profile_names, profile_spec
for n in profile_names(cfg):
    s = profile_spec(cfg, n)
    print("  %-6s label=%s boards=%s top_k=%s min_group=%s" % (
        n, s.get("label"), s.get("boards"),
        (s.get("signals") or {}).get("top_k_recommend"),
        (s.get("ml") or {}).get("label_min_group")))
print()
print("signals.top_k_recommend:", cfg["signals"].get("top_k_recommend"))
print("cost components:", {k: cfg["backtest"][k] for k in ("commission_rate","stamp_tax_rate","slippage","transfer_fee_rate")})
