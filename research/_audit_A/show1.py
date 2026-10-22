# -*- coding: utf-8 -*-
import json

d = json.load(open(r"E:\ai-quant\research\_audit_A\probe1.json", encoding="utf-8"))
print("--- DBSTAT ---", d["dbstat"])
print("--- daily_bar data_version ---")
print(json.dumps(d["data_versions"], ensure_ascii=False))
print("--- daily_valuation data_version ---")
print(json.dumps(d["dv_valuation"], ensure_ascii=False))
print("--- fundamental data_version ---")
print(json.dumps(d["dv_fundamental"], ensure_ascii=False))
print("--- SCHEMA ---")
for t, cols in d["schema"].items():
    pk = [c["name"] for c in cols if c["pk"]]
    print(f"{t}: PK={pk}")
    print("   " + ", ".join(f"{c['name']}:{c['type']}{'*' if c['notnull'] else ''}" for c in cols))
