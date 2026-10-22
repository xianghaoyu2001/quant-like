"""只读探针：P0-1 特征阶段估值表取数窗口 —— 修复前/后从 daily_valuation 读取的
行数、查询计划与内存估算对比（生产库只读，不写库、不跑周期）。

用法（PowerShell）：
    & 'D:/ai-quant-data/venv/Scripts/python.exe' research/_impl_mem/probe_valuation_window.py

输出：research/_impl_mem/probe_result.json + 控制台报告（Markdown）。
严格只读：sqlite3.connect("file:E:/aiq-portable/data/aiq.db?mode=ro", uri=True)。
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

DB = "file:E:/aiq-portable/data/aiq.db?mode=ro"
OUT = Path(__file__).resolve().parent
ASOF = None          # 由 daily_bar 数据末日在 main() 里确定（= FeatureStage 的 asof）
VAL_LOAD_DAYS = 120  # aiq/pipeline/stages/features.py::_VALUATION_LOAD_LOOKBACK_DAYS
PB_YEARS = 3         # ml.valuation_window_years 缺省值


def conn() -> sqlite3.Connection:
    c = sqlite3.connect(DB, uri=True)
    c.row_factory = sqlite3.Row
    return c


def _count(c, sql, params=()):
    t0 = time.time()
    n = c.execute(sql, params).fetchone()[0]
    return int(n), round((time.time() - t0) * 1000, 1)


def _plan(c, sql, params=()):
    return [" ".join(str(x) for x in r) for r in
            c.execute("EXPLAIN QUERY PLAN " + sql, params)]


def _mem_per_row_dict(c, sql, params, sample=20000) -> float:
    """list[dict] 路径的单行常驻字节（sys.getsizeof 上界口径，仅作对照）。"""
    rows = c.execute(sql, params).fetchmany(sample)
    if not rows:
        return 0.0
    total = 0
    for r in rows:
        d = dict(r)
        total += sys.getsizeof(d) + sum(
            sys.getsizeof(k) + sys.getsizeof(v) for k, v in d.items())
    return total / len(rows)


def _struct_bpr(rows: list) -> tuple[float, float]:
    """返回 (list[dict] 字节/行, pd.DataFrame(list[dict]) 字节/行)。

    两段结构与旧代码一致：store.query() 先返回 list[dict]，随后
    pd.DataFrame(rows)（逐 symbol 一次）。转换期两者共存 → 峰值按和计。
    """
    import tracemalloc
    n = len(rows)
    tracemalloc.start()
    dicts = [dict(r) for r in rows]
    cur1, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    tracemalloc.start()
    _df = pd.DataFrame(dicts)
    cur2, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return cur1 / n, cur2 / n


def _df_convert_bpr(c, sql, params, symbols: list[str] | None = None,
                    sample_syms=120) -> float:
    """路径 1 后半段：逐 symbol 转 DataFrame 的增量字节/行（旧代码的第二步）。"""
    import tracemalloc
    rows = c.execute(sql, params).fetchall() if symbols is None else \
        c.execute(sql + f" AND symbol IN ({','.join('?' * len(symbols))})",
                  list(params) + symbols).fetchall()
    if not rows:
        return 0.0
    by_sym: dict[str, list[dict]] = {}
    for r in rows:
        by_sym.setdefault(r["symbol"], []).append(dict(r))
    picked = list(by_sym)[:sample_syms]
    tracemalloc.start()
    try:
        frames = {s: pd.DataFrame(by_sym[s]) for s in picked}
        current, _ = tracemalloc.get_traced_memory()
        n = sum(len(by_sym[s]) for s in picked)
        del frames
        return current / n if n else 0.0
    finally:
        tracemalloc.stop()


def _pb_pct_parity(c, industries: list[str], ind_of: dict[str, str],
                   tail_dates: int = 20) -> dict:
    """f_ind_pb_pct 在"全历史"与"近 3 年窗口"下的数值一致性（尾部日期）。"""
    syms = [s for s, ind in ind_of.items() if ind in industries]
    if not syms:
        return {"skipped": "no symbols"}
    ph = ",".join("?" * len(syms))
    sql = (f"SELECT trade_date, symbol, pb_mrq FROM daily_valuation "
           f"WHERE pb_mrq IS NOT NULL AND symbol IN ({ph})")
    full = pd.DataFrame([dict(r) for r in c.execute(sql, list(syms))])
    if full.empty:
        return {"skipped": "no valuation rows"}
    lo = (pd.Timestamp(ASOF) - pd.Timedelta(days=365 * PB_YEARS)).strftime("%Y-%m-%d")
    win = full[(full["trade_date"] >= lo) & (full["trade_date"] <= ASOF)]

    def _pct(frame: pd.DataFrame) -> pd.DataFrame:
        f = frame[["trade_date", "symbol", "pb_mrq"]].copy()
        f["trade_date"] = f["trade_date"].astype(str).str[:10]
        f = f.dropna(subset=["pb_mrq"])
        f = f[f["symbol"].isin(syms)]
        pb = f.pivot(index="trade_date", columns="symbol", values="pb_mrq").sort_index()
        _ind = pd.Series({s: ind_of[s] for s in syms}, name="industry").rename_axis("symbol")
        pb_med = pb.T.join(_ind).groupby("industry").median().T
        return pb_med.rolling(250, min_periods=120).apply(
            lambda s: (s.iloc[-1] >= s).mean(), raw=False)

    a, b = _pct(full), _pct(win)
    tail = [d for d in a.index if d >= sorted(b.index)[-tail_dates]][-tail_dates:]
    da, db = a.loc[tail], b.loc[tail]
    both = da.notna() & db.notna()
    diff = (da - db).abs()
    return {
        "industries": list(da.columns),
        "rows_full": int(len(full)),
        "rows_window_3y": int(len(win)),
        "tail_dates": [str(x) for x in tail],
        "compared_cells": int(both.sum().sum()),
        "max_abs_diff": float(diff[both].max().max()) if both.to_numpy().any() else None,
        "na_mismatch": int((da.isna() != db.isna()).sum().sum()),
    }


def main() -> None:
    global ASOF
    c = conn()
    res: dict = {}

    ASOF = c.execute("SELECT MAX(trade_date) AS m FROM daily_bar").fetchone()["m"]
    res["asof"] = ASOF
    res["val_total_rows"] = c.execute("SELECT COUNT(*) FROM daily_valuation").fetchone()[0]
    res["val_distinct_symbols"] = c.execute(
        "SELECT COUNT(DISTINCT symbol) FROM daily_valuation").fetchone()[0]
    res["val_distinct_dates"] = c.execute(
        "SELECT COUNT(DISTINCT trade_date) FROM daily_valuation").fetchone()[0]
    res["val_versions"] = [list(r) for r in c.execute(
        "SELECT data_version, COUNT(*) FROM daily_valuation GROUP BY 1 "
        "ORDER BY 2 DESC LIMIT 5")]
    res["instrument_rows"] = c.execute("SELECT COUNT(*) FROM instrument").fetchone()[0]
    res["instrument_with_industry"] = c.execute(
        "SELECT COUNT(*) FROM instrument WHERE industry IS NOT NULL AND industry!=''"
    ).fetchone()[0]

    dv = res["val_versions"][0][0] if res["val_versions"] else "v1"
    res["data_version_used"] = dv

    # ---------- 路径 1：FeatureStage.load_valuation_many（原无窗口） ----------
    lo120 = (pd.Timestamp(ASOF) - pd.Timedelta(days=VAL_LOAD_DAYS)).strftime("%Y-%m-%d")
    _from = (" FROM daily_valuation WHERE data_version=? "
             "AND symbol IN (SELECT symbol FROM instrument)")
    sql1_old, sql1_new = "SELECT COUNT(*)" + _from, "SELECT COUNT(*)" + _from + \
        " AND trade_date>=? AND trade_date<=?"
    n1o, t1o = _count(c, sql1_old, (dv,))
    n1n, t1n = _count(c, sql1_new, (dv, lo120, ASOF))
    res["path1"] = {
        "name": "FeatureStage load_valuation_many",
        "window_new": [lo120, ASOF],
        "old_rows": n1o, "new_rows": n1n,
        "ratio": round(n1o / n1n, 1) if n1n else None,
        "old_count_ms": t1o, "new_count_ms": t1n,
        "plan_old": _plan(c, "SELECT *" + _from, (dv,)),
        "plan_new": _plan(c, "SELECT *" + _from +
                          " AND trade_date>=? AND trade_date<=?", (dv, lo120, ASOF)),
    }
    sql1_sample = ("SELECT *" + _from + " AND trade_date>=? AND trade_date<=?")
    # load_valuation_many 原始形态：store.query() 返回 list[dict]，
    # FeatureStage 随后逐 symbol pd.DataFrame(rows)。两段结构在转换期共存。
    bpr_rows, bpr_df = _struct_bpr(c.execute(sql1_sample,
                                             (dv, lo120, ASOF)).fetchmany(50000))
    res["path1"].update({
        "bytes_per_row_list": round(bpr_rows, 1),
        "bytes_per_row_df": round(bpr_df, 1),
        "bytes_per_row_total": round(bpr_rows + bpr_df, 1),
        "bytes_per_row_sysgetsizeof_upper": round(
            _mem_per_row_dict(c, sql1_sample, (dv, lo120, ASOF)), 1),
    })
    for tag in ("old", "new"):
        n = n1o if tag == "old" else n1n
        res["path1"][f"{tag}_mb_rows"] = round(n * bpr_rows / 1024 / 1024, 1)
        res["path1"][f"{tag}_mb_df"] = round(n * bpr_df / 1024 / 1024, 1)
        res["path1"][f"{tag}_mb"] = round(n * (bpr_rows + bpr_df) / 1024 / 1024, 1)
    res["path1"]["saved_mb"] = round(res["path1"]["old_mb"] - res["path1"]["new_mb"], 1)

    # ---------- 路径 2：_build_ind_state 的 pb 分位（原全见行无窗口） ----------
    sql2_old = "SELECT COUNT(*) FROM daily_valuation WHERE pb_mrq IS NOT NULL"
    sql2_new = ("SELECT COUNT(*) FROM daily_valuation WHERE pb_mrq IS NOT NULL "
                "AND trade_date>=? AND trade_date<=?")
    lo_pb = (pd.Timestamp(ASOF) - pd.Timedelta(days=365 * PB_YEARS)).strftime("%Y-%m-%d")
    n2o, t2o = _count(c, sql2_old)
    n2n, t2n = _count(c, sql2_new, (lo_pb, ASOF))
    sql2 = "SELECT trade_date, symbol, pb_mrq FROM daily_valuation WHERE pb_mrq IS NOT NULL"
    res["path2"] = {
        "name": "_build_ind_state pb 分位",
        "window_new": [lo_pb, ASOF],
        "old_rows": n2o, "new_rows": n2n,
        "ratio": round(n2o / n2n, 1) if n2n else None,
        "old_count_ms": t2o, "new_count_ms": t2n,
        "plan_old": _plan(c, sql2),
        "plan_new": _plan(c, sql2 + " AND trade_date>=? AND trade_date<=?", (lo_pb, ASOF)),
    }
    # _build_ind_state 原始形态：store.query() 返回 list[dict] → pd.DataFrame(rows)
    _sql2_win = sql2 + " AND trade_date>=? AND trade_date<=?"
    _bpr2_rows, bpr2 = _struct_bpr(c.execute(_sql2_win, (lo_pb, ASOF)).fetchmany(50000))
    res["path2"]["bytes_per_row_rows"] = round(_bpr2_rows, 1)
    res["path2"]["bytes_per_row"] = round(bpr2, 1)
    res["path2"]["old_mb"] = round(n2o * (bpr2 + _bpr2_rows) / 1024 / 1024, 1)
    res["path2"]["new_mb"] = round(n2n * (bpr2 + _bpr2_rows) / 1024 / 1024, 1)
    res["path2"]["saved_mb"] = round((n2o - n2n) * (bpr2 + _bpr2_rows) / 1024 / 1024, 1)
    res["both_paths_saved_mb"] = round(
        res["path1"]["saved_mb"] + res["path2"]["saved_mb"], 1)
    res["peak_old_mb"] = round(res["path1"]["old_mb"] + res["path2"]["old_mb"], 1)
    res["peak_new_mb"] = round(res["path1"]["new_mb"] + res["path2"]["new_mb"], 1)

    # 窗口长度敏感度（路径 1：估值只需决策日附近 + ffill 种子）
    _from1 = _from
    sens1 = {}
    for d in (30, 60, 120):
        lo = (pd.Timestamp(ASOF) - pd.Timedelta(days=d)).strftime("%Y-%m-%d")
        n, _ = _count(c, "SELECT COUNT(*)" + _from1 +
                      " AND trade_date>=? AND trade_date<=?", (dv, lo, ASOF))
        sens1[f"{d}d"] = {"rows": n,
                          "mb": round(n * (bpr_rows + bpr_df) / 1024 / 1024, 1)}
    res["path1_window_sensitivity"] = sens1

    # 事故当日口径（9-30 停摆时的 asof = 2026-09-30）——与 10-22 数据末日对照
    _i_asof = "2026-09-30"
    _i_lo120 = (pd.Timestamp(_i_asof) - pd.Timedelta(days=VAL_LOAD_DAYS)).strftime("%Y-%m-%d")
    _i_lo_pb = (pd.Timestamp(_i_asof) - pd.Timedelta(days=365 * PB_YEARS)).strftime("%Y-%m-%d")
    res["incident_asof_20260930"] = {
        "path1_old_rows": n1o,
        "path1_new_rows": _count(c, sql1_new, (dv, _i_lo120, _i_asof))[0],
        "path2_old_rows": n2o,
        "path2_new_rows": _count(c, sql2_new, (_i_lo_pb, _i_asof))[0],
    }

    # 窗口年数敏感度（PB 分位：250 日均线 + min_periods=120，3 年是安全下界）
    sens = {}
    for y in (1, 2, 3, 5):
        lo = (pd.Timestamp(ASOF) - pd.Timedelta(days=365 * y)).strftime("%Y-%m-%d")
        n, _ = _count(c, sql2_new, (lo, ASOF))
        sens[f"{y}y"] = {"rows": n,
                          "mb": round(n * (bpr2 + _bpr2_rows) / 1024 / 1024, 1)}
    res["pb_window_sensitivity"] = sens

    # ---------- 语义一致性：全历史 vs 3 年窗口的 f_ind_pb_pct ----------
    ind_rows = c.execute(
        "SELECT symbol, industry FROM instrument "
        "WHERE industry IS NOT NULL AND industry!=''").fetchall()
    ind_of = {r["symbol"]: r["industry"] for r in ind_rows}
    cnt: dict[str, int] = {}
    for s, i in ind_of.items():
        cnt[i] = cnt.get(i, 0) + 1
    picked = [i for i, _ in sorted(cnt.items(), key=lambda kv: -kv[1])[:3]]
    res["pb_pct_parity"] = _pb_pct_parity(c, picked, ind_of)
    res["pb_pct_parity"]["picked_by_size"] = picked

    (OUT / "probe_result.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 控制台报告 ----------
    print(f"# 生产库只读探针（asof={ASOF}，data_version={dv}）\n")
    print(f"- daily_valuation 总行数：{res['val_total_rows']:,}")
    print(f"- 覆盖 symbol/日期：{res['val_distinct_symbols']:,} 只 / "
          f"{res['val_distinct_dates']:,} 天")
    print(f"- instrument：{res['instrument_rows']:,} 行"
          f"（含行业 {res['instrument_with_industry']:,}）\n")
    for key in ("path1", "path2"):
        p = res[key]
        print(f"## {p['name']}")
        print(f"- 修复前（无窗口）：{p['old_rows']:,} 行 ≈ {p['old_mb']} MB")
        print(f"- 修复后（窗口 {p['window_new'][0]} ~ {p['window_new'][1]}）："
              f"{p['new_rows']:,} 行 ≈ {p['new_mb']} MB")
        print(f"- 降幅：{p['ratio']}× / 省 {p['saved_mb']} MB")
        if "bytes_per_row_df" in p:
            print(f"- 单行实测：list[dict] {p['bytes_per_row_list']} B + "
                  f"pd.DataFrame {p['bytes_per_row_df']} B "
                  f"= {p['bytes_per_row_total']} B/行"
                  f"（sys.getsizeof 上界口径 {p['bytes_per_row_sysgetsizeof_upper']} B）")
            print(f"- 其中 list[dict]：{p['old_mb_rows']} MB → {p['new_mb_rows']} MB；"
                  f"DataFrame：{p['old_mb_df']} MB → {p['new_mb_df']} MB")
        else:
            print(f"- 单行实测：list[dict] {p['bytes_per_row_rows']} B + "
                  f"pd.DataFrame {p['bytes_per_row']} B/行")
        print(f"- 计数耗时（覆盖扫描）：{p['old_count_ms']} ms → {p['new_count_ms']} ms")
        print(f"- EXPLAIN 旧：{p['plan_old']}")
        print(f"- EXPLAIN 新：{p['plan_new']}\n")
    print(f"## 两处合计：峰值估算 {res['peak_old_mb']} MB → "
          f"{res['peak_new_mb']} MB（少 {res['both_paths_saved_mb']} MB/周期）")
    print("（口径：list[dict] 实测字节 + 逐 symbol DataFrame 共存期新增字节；"
          "共享字符串只计一次 → 偏保守）\n")
    print("## 路径 1 窗口长度敏感度（估值只需决策日附近 + ffill 种子）")
    for k, v in res["path1_window_sensitivity"].items():
        print(f"- {k}: {v['rows']:,} 行 ≈ {v['mb']} MB")
    print("\n## PB 分位窗口敏感度（min_periods=120 / rolling 250）")
    for k, v in sens.items():
        print(f"- {k}: {v['rows']:,} 行 ≈ {v['mb']} MB")
    inc = res["incident_asof_20260930"]
    print(f"\n## 事故当日口径（asof=2026-09-30）")
    print(f"- 路径 1：{inc['path1_old_rows']:,} → {inc['path1_new_rows']:,} 行")
    print(f"- 路径 2：{inc['path2_old_rows']:,} → {inc['path2_new_rows']:,} 行")
    par = res["pb_pct_parity"]
    print(f"\n## f_ind_pb_pct 语义一致性（{'/'.join(par.get('picked_by_size', []))}）")
    print(f"- 全历史 {par.get('rows_full'):,} 行 vs 3 年窗口 "
          f"{par.get('rows_window_3y'):,} 行")
    print(f"- 比对 {par.get('compared_cells')} 个 (日期×行业) 单元格，"
          f"max|diff|={par.get('max_abs_diff')}，NaN 错位={par.get('na_mismatch')}")


if __name__ == "__main__":
    main()
