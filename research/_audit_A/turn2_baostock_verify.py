# -*- coding: utf-8 -*-
"""用 baostock 的 tradestatus 独立校验停牌推导（权威第三方口径）。

baostock query_history_k_data_plus(fields="date,tradestatus,close,volume")
  tradestatus: 1=正常交易, 0=停牌
对每只抽样股票：
  - 拉取 baostock 的 tradestatus=0 日期集合（权威停牌日）
  - 与库内 (volume<=0 AND open=close) 候选集合比对
  - 统计 TP / FP / FN
输出 JSON。只读库 + 只读 baostock，不写任何东西。
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DB = "E:/aiq-portable/data/aiq.db"
OUT = Path(r"E:\ai-quant\research\_audit_A\turn2_baostock_verify.json")

# 抽样：最长停牌段 Top10 + 若干短停牌股（含科创板/创业板/主板）
SAMPLES = [
    "000670", "002656", "002731", "600289", "002564", "600777",
    "002309", "600530", "603377", "688121",
    "600519", "000001", "300750", "688981", "920000",
]


def _bs_code(sym: str) -> str:
    if sym.startswith("6"):
        return "sh." + sym
    if sym.startswith(("4", "8", "920")):
        return "bj." + sym
    return "sz." + sym


def bs_suspended_days(sym: str) -> dict[str, str]:
    import baostock as bs
    rs = bs.query_history_k_data_plus(
        _bs_code(sym), "date,tradestatus,volume,close",
        start_date="2021-07-01", end_date="2026-10-22",
        frequency="d", adjustflag="3")
    out: dict[str, str] = {}
    while rs.error_code == "0" and rs.next():
        row = rs.get_row_data()
        out[row[0]] = row[1]
    return out


def main() -> int:
    import baostock as bs
    lg = bs.login()
    print("baostock login:", lg.error_code, lg.error_msg, flush=True)
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=30)
    con.row_factory = sqlite3.Row

    # 库内候选（口径与回填脚本一致）
    cand = {}
    for r in con.execute(
            "SELECT symbol, trade_date FROM daily_bar WHERE data_version='v1' "
            "AND (volume IS NULL OR volume<=0) AND open=close AND suspended=0"):
        cand.setdefault(r["symbol"], set()).add(r["trade_date"])
    # 库内已标记
    marked = {}
    for r in con.execute(
            "SELECT symbol, trade_date FROM daily_bar WHERE data_version='v1' AND suspended=1"):
        marked.setdefault(r["symbol"], set()).add(r["trade_date"])

    result = {"samples": [], "totals": {}}
    tp = fp = fn = tn = 0
    try:
        for sym in SAMPLES:
            try:
                st = bs_suspended_days(sym)
            except Exception as e:  # noqa: BLE001
                result["samples"].append({"symbol": sym, "error": str(e)[:120]})
                continue
            if not st:
                result["samples"].append({"symbol": sym, "error": "baostock 无数据"})
                continue
            bs_off = {d for d, v in st.items() if v == "0"}
            lib = cand.get(sym, set()) | marked.get(sym, set())
            _tp = len(bs_off & lib)
            _fp = len(lib - bs_off)
            _fn = len(bs_off - lib)
            _tn = len(set(st) - bs_off - lib)
            tp += _tp
            fp += _fp
            fn += _fn
            tn += _tn
            result["samples"].append({
                "symbol": sym, "bs_rows": len(st), "bs_suspended": len(bs_off),
                "lib_candidates": len(lib), "tp": _tp, "fp": _fp, "fn": _fn,
                "fp_sample": sorted(lib - bs_off)[:5],
                "fn_sample": sorted(bs_off - lib)[:5],
            })
            print(f"{sym}: baostock停牌={len(bs_off):4d} 库内={len(lib):4d} "
                  f"TP={_tp:4d} FP={_fp:3d} FN={_fn:4d}", flush=True)
    finally:
        bs.logout()
        con.close()

    tot = tp + fp + fn
    result["totals"] = {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "recall": round(tp / (tp + fn), 4) if tp + fn else None,
    }
    print(json.dumps(result["totals"], ensure_ascii=False))
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("written:", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
