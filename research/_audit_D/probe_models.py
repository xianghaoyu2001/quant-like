import os, sys, json
os.environ.setdefault("AIQ_CONFIG", r"E:\aiq-portable\config\config.yaml")
sys.path.insert(0, r"E:\ai-quant")
import joblib
from pathlib import Path
d = Path(r"E:\aiq-portable\data\models")
for nm in ("lgb_lgb_20261023_053247_main.joblib", "lgb_lgb_20261023_053247_main_sel.joblib",
           "lgb_lgb_20261023_040631_star.joblib"):
    p = d / nm
    if not p.exists():
        print("MISSING", nm); continue
    a = joblib.load(p)
    print("==", nm, type(a).__name__)
    if isinstance(a, dict):
        for k, v in a.items():
            s = str(v)
            print("     %-24s %s" % (k, s[:150].replace("\n", " ")))
    print()
