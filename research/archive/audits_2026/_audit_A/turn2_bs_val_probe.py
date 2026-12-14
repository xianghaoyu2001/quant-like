# -*- coding: utf-8 -*-
"""探针：baostock 逐日估值（peTTM/pbMRQ/psTTM/turn）在最近 2 周是否可用 + 覆盖面。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import baostock as bs  # noqa: E402

SAMPLES = ["600519", "000001", "688981", "300750", "002731", "920000", "601398", "301001"]


def code(sym: str) -> str:
    if sym.startswith("6"):
        return "sh." + sym
    if sym.startswith(("4", "8", "920")):
        return "bj." + sym
    return "sz." + sym


lg = bs.login()
print("login:", lg.error_code, lg.error_msg)
out = {}
try:
    for sym in SAMPLES:
        rs = bs.query_history_k_data_plus(
            code(sym), "date,peTTM,pbMRQ,psTTM,turn,tradestatus",
            start_date="2026-09-20", end_date="2026-10-23", frequency="d", adjustflag="3")
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        print(f"--- {sym} ({code(sym)}) err={rs.error_code} {rs.error_msg[:40]} rows={len(rows)}")
        for r in rows[-6:]:
            print("   ", r)
        out[sym] = {"n": len(rows), "last": rows[-1] if rows else None}
finally:
    bs.logout()
Path(r"E:\ai-quant\research\_audit_A\turn2_bs_val.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
