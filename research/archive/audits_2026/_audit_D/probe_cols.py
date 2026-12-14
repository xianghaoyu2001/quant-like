import os, sys, json
os.environ.setdefault("AIQ_CONFIG", r"E:\aiq-portable\config\config.yaml")
sys.path.insert(0, r"E:\ai-quant")
import joblib, pandas as pd
from pathlib import Path
d = Path(r"E:\aiq-portable\data\models")
for nm in ("lgb_lgb_20261023_053247_main.joblib", "lgb_lgb_20261023_053247_main_sel.joblib",
           "lgb_lgb_20261023_040631_star.joblib"):
    a = joblib.load(d / nm)
    cols = a["cols"]
    print("== %s  n_cols=%d  n_seeds=%s" % (nm, len(cols), a.get("n_seeds")))
    print("   cols:", cols)
    print()
cache = pd.read_pickle(r"E:\aiq-portable\data\cache\features_683b3e19a4f04503.pkl")
base = [c for c in cache.columns if c.startswith("f_")]
print("cache base f_* cols: %d" % len(base))
a = joblib.load(d / "lgb_lgb_20261023_053247_main.joblib")
need = set(a["cols"])
have = set(base)
print("model needs but cache lacks: ", sorted(need - have))
print("cache has but model ignores: ", sorted(have - need))
print("cat_cols:", a["cat_cols"], " n_cat:", len(a["cat_categories"].get("f_industry_code", [])))
print("fillers n:", len(a["fillers"]))
print("scaler_cols n:", len(a["scaler_cols"]))
