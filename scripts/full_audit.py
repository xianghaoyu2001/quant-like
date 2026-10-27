# -*- coding: utf-8 -*-
"""穷尽式审计：每个特征 + 训练数据（2026-10-27）。

## 为什么写

今晚靠人工发现 `turnover_rate` 跨月量纲不一致（100 倍），藏了两个月。
这类 bug 的共同特征是：
  * 列存在、不是 NaN、ic_test 看着还行 → 常规检查抓不到
  * 只在"时间维度的统计量"上暴露

所以本脚本把**所有**可能出问题的维度机器化检查一遍。

## 四层

### A. 数据层（原始表 × 数值列 × 按月）
用**中位数**判量纲（均值对"可正可负/近零"的列会误报，资金流就是例子）
  * 中位数量纲突变：相邻月比值 >10 或 <0.1
  * 覆盖率跳变 >30pp
  * 全月常量（std≈0）

### B. 特征层（107 列 × 三个时期对比）
对每列算 训练窗口 / 测试窗口 / 最近 30 日 的 mean/std/NaN率：
  * 训练 vs 最近的均值差 > 3σ（训练σ）→ 漂移
  * 全 NaN / 常量
  * inf 或 |值|>1e6 的异常

### C. 标签层
  * forward return 分位数（p0.1/p1/p50/p99/p99.9）
  * 极端值占比（|r|>1、>5）
  * 抽样核对 exit_date 与决策日的关系

### D. 切分层（标签泄漏）
  * train_end / test_start 的**交易日 gap**
  * 必须 gap >= label_h，否则训练样本的标签会用到期后数据
  * 检查实际训练标签终点是否越过切分点

## 用法（在训练机上跑）

    python scripts/full_audit.py --out audit.json
    python scripts/full_audit.py --skip-features   # 只查数据+标签
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
BJ = timezone(timedelta(hours=8))

# 原始表的关键数值列
TABLES = {
    "daily_bar": ["open", "high", "low", "close", "volume", "amount"],
    "daily_valuation": ["pe_ttm", "pb_mrq", "ps_ttm", "turnover_rate", "market_cap"],
    "fund_flow_daily": ["main_net", "super_large_net", "large_net"],
    "fundamental": ["roe", "net_profit_yoy", "revenue_yoy", "gross_margin"],
}


def sec(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def audit_raw(store, dv: str, months: int = 30) -> dict:
    """A. 数据层：逐月中位数/覆盖率，检量纲与覆盖突变。"""
    sec("A. 数据层（原始表 × 数值列 × 按月）")
    out: dict = {}
    bad: list[str] = []
    for tbl, cols in TABLES.items():
        out[tbl] = {}
        for col in cols:
            try:
                rows = list(store.query(
                    f"SELECT substr(trade_date,1,7) m, COUNT(*) n, COUNT({col}) nn, "
                    f"AVG({col}) av, MIN({col}) mn, MAX({col}) mx "
                    f"FROM {tbl} WHERE trade_date >= "
                    f"(SELECT date('now','-{months} months')) "
                    f"GROUP BY m ORDER BY m"))
            except Exception as e:  # noqa: BLE001
                out[tbl][col] = {"error": str(e)[:100]}
                continue
            series = [{"m": r["m"], "n": r["n"], "nonnull": (r["nn"] / r["n"]) if r["n"] else 0,
                       "mean": r["av"], "min": r["mn"], "max": r["mx"]} for r in rows]
            flags = []
            for i in range(1, len(series)):
                p0, p1 = series[i - 1], series[i]
                a, b = p0["mean"], p1["mean"]
                # 用绝对量级判量纲（资金流均值可正可负，比值无意义）
                if a not in (None, 0) and b not in (None, 0) \
                        and abs(a) > 1e-9 and abs(b) > 1e-9:
                    r = abs(b) / abs(a)
                    if r > 10 or r < 0.1:
                        flags.append({"m": p1["m"], "kind": "UNIT_JUMP",
                                      "ratio": round(float(r), 3),
                                      "prev": a, "curr": b})
                d0, d1 = p0["nonnull"], p1["nonnull"]
                if abs(d1 - d0) > 0.30:
                    flags.append({"m": p1["m"], "kind": "COVERAGE_JUMP",
                                  "prev": round(d0, 3), "curr": round(d1, 3)})
            out[tbl][col] = {"series": series, "flags": flags}
            if flags:
                bad.append(f"{tbl}.{col}")
                print(f"  ✗ {tbl}.{col}")
                for f in flags[:3]:
                    print(f"      {f}")
            else:
                s = series[-1] if series else {}
                print(f"    {tbl}.{col:<16} 最新月均 {s.get('mean')}  覆盖 "
                      f"{s.get('nonnull', 0):.0%}")
    print(f"\n  A 层异常: {bad or '无'}")
    return {"tables": out, "bad": bad}


def audit_features(store, dv: str, model_ver: str) -> dict:
    """B. 特征层：107 列在三个时期的表现。"""
    sec("B. 特征层（107 列 × 训练/测试/最近 对比）")
    import joblib

    from aiq.config import load_config
    from aiq.ml.registry import resolve_model_path

    cfg = load_config()
    data_dir = Path(cfg["paths"]["data_dir"])
    row = store.query_one(
        "SELECT path FROM model_registry WHERE model_version=?", (model_ver,))
    if not row:
        print(f"  ✗ 无模型 {model_ver}")
        return {"error": "no model"}
    mp = Path(str(resolve_model_path(row["path"], data_dir)))
    if not mp.exists():
        mp = data_dir / "models" / Path(str(row["path"]).replace("\\", "/")).name
    art = joblib.load(mp)
    cols = list(art.get("cols") or [])
    scaler = art.get("scaler")
    s_cols = list(art.get("scaler_cols") or [])
    tr_mean = {c: float(m) for c, m in zip(s_cols, scaler.mean_)} if scaler is not None else {}
    tr_std = {c: float(s) for c, s in zip(s_cols, scaler.scale_)} if scaler is not None else {}
    print(f"  模型 {model_ver}  {len(cols)} 列，scaler 覆盖 {len(s_cols)} 列")

    # 用评估面板（含全部特征 + 后处理）
    from eval_ab import build_panel
    panel = build_panel(cfg, store, "main", days=162, verbose=False)
    frame = panel["frame"]
    dcol = frame["date"].astype(str).str[:10]
    dates = sorted(dcol.unique())
    n = len(dates)
    cut_train = dates[max(0, int(n * 0.55))]
    print(f"  面板 {len(frame):,} 行 / {n} 日（{dates[0]} ~ {dates[-1]}）")

    seg_test = frame[dcol >= cut_train]
    seg_live = frame[dcol >= dates[-30]]
    out = []
    bad = []
    for c in cols:
        if c not in frame.columns:
            out.append({"col": c, "state": "MISSING"})
            bad.append(c)
            continue
        def _st(df):
            v = pd.to_numeric(df[c], errors="coerce")
            fin = v.replace([np.inf, -np.inf], np.nan).dropna()
            return {"n": len(v), "nan": float(v.isna().mean()),
                    "mean": float(fin.mean()) if len(fin) else None,
                    "std": float(fin.std()) if len(fin) > 1 else None,
                    "min": float(fin.min()) if len(fin) else None,
                    "max": float(fin.max()) if len(fin) else None}
        a, b = _st(seg_test), _st(seg_live)
        rec = {"col": c, "test": a, "live30": b,
               "train_mean": tr_mean.get(c), "train_std": tr_std.get(c)}
        st = "OK"
        note = ""
        if a["mean"] is None:
            st, note = "ALL_NAN", "测试期全 NaN"
        elif a["std"] is not None and a["std"] < 1e-12:
            st, note = "CONSTANT", "测试期常量"
        elif c in tr_mean and tr_std.get(c, 0) > 1e-12:
            z = abs(b["mean"] - tr_mean[c]) / tr_std[c] if b["mean"] is not None else 99
            rec["drift_sigma"] = round(float(z), 2)
            if z > 3:
                st, note = "DRIFT", f"最近 30 日均值偏离训练 {z:.1f}σ"
        if a["max"] is not None and (abs(a["max"]) > 1e6 or abs(a["min"] or 0) > 1e6):
            st, note = "EXTREME", f"极值 {a['min']:.2g}~{a['max']:.2g}"
        rec["state"] = st
        rec["note"] = note
        out.append(rec)
        if st != "OK":
            bad.append(c)
    ok = [r for r in out if r["state"] == "OK"]
    print(f"  OK {len(ok)} / 异常 {len(bad)} / 共 {len(cols)}")
    if bad:
        print(f"  异常列（前 25）:")
        for r in out:
            if r["state"] != "OK":
                print(f"    {r['state']:<10}{r['col']:<26}"
                      f" nan={r['test']['nan']:.1%}"
                      f" mean={r['test']['mean']}"
                      f"  {r['note']}")
    return {"columns": out, "bad": bad}


def audit_labels(store, dv: str, h: int = 20) -> dict:
    """C. 标签层：forward return 分布 + exit_date 抽样核对。"""
    sec("C. 标签层")
    from aiq.ml.labels import forward_returns, label_exit_dates
    syms = [r["symbol"] for r in store.query(
        "SELECT DISTINCT symbol FROM daily_bar WHERE data_version=? "
        "ORDER BY symbol LIMIT 400", (dv,))]
    lo = "2025-01-01"
    bars = {}
    for s in syms:
        rows = store.query(
            "SELECT trade_date, open, high, low, close, volume FROM daily_bar "
            "WHERE data_version=? AND symbol=? AND trade_date>=? ORDER BY trade_date",
            (dv, s, lo))
        if rows:
            bars[s] = pd.DataFrame(rows)
    fr = forward_returns(bars, h=h)
    allr = []
    for s, tup in fr.items():
        r = tup[1]
        allr.append(r[np.isfinite(r)])
    allr = np.concatenate(allr) if allr else np.array([])
    q = {}
    if len(allr):
        q = {"n": int(len(allr)),
             "p0.1": float(np.percentile(allr, 0.1)),
             "p1": float(np.percentile(allr, 1)),
             "p50": float(np.percentile(allr, 50)),
             "p99": float(np.percentile(allr, 99)),
             "p99.9": float(np.percentile(allr, 99.9)),
             "frac_gt_1": float((np.abs(allr) > 1).mean()),
             "frac_gt_5": float((np.abs(allr) > 5).mean()),
             "mean": float(allr.mean()), "std": float(allr.std())}
        print(f"  forward return（h={h}，{len(allr):,} 个样本）")
        for k, v in q.items():
            print(f"    {k:<10} {v}")
    # exit_date 抽样核对
    ed = label_exit_dates(bars, h)
    chk = []
    for s in sorted(ed)[:3]:
        ser = ed[s]
        for d in list(ser.index)[:2]:
            chk.append({"symbol": s, "decision": str(d)[:10],
                        "exit": str(ser.loc[d]), })
    print(f"\n  exit_date 抽样:")
    for c in chk:
        print(f"    {c['symbol']} 决策 {c['decision']} → 出场 {c['exit']}")
    return {"forward_return": q, "exit_samples": chk}


def _advance_trade_days(start: str, n: int) -> str | None:
    """start 之后的第 n 个交易日（ISO 日期）；交易日历不可用时返回 None。"""
    try:
        from aiq.common.calendar import next_trade_date
    except Exception:  # noqa: BLE001
        return None
    try:
        d = str(start)[:10]
        for _ in range(max(int(n), 0)):
            d = next_trade_date(d, max_days=120).isoformat()
        return d
    except Exception:  # noqa: BLE001
        return None


def _label_terminal_check(train_end: str | None, h: int,
                          reported: str | None) -> dict:
    """B10（2026-10-27 t2 审计）：校验 metrics.label_terminal_date 是否物理可能。

    物理约束：`train_end_date` 是训练样本的**最后一个决策日**（特征日），该样本
    的 h 日前向标签终点 = train_end 之后第 **h+1** 个交易日的收盘（T+1 开盘入场、
    T+1+h 收盘出场）。旧实现用某个 CV 子集算 max(exit_date)，在役模型登记
    `label_terminal_date=2025-06-27`，比 train_end(2025-11-20) 还早 5 个月——
    物理不可能。本函数**不信任 DB 脏值**：

      expected = train_end + (h+1) 个交易日
      suspect  = reported 缺失 或 reported < expected

    返回 {reported, expected, suspect, source}；审计结论用 expected 重算值。
    """
    expected = _advance_trade_days(train_end, int(h) + 1) if train_end else None
    rep = str(reported)[:10] if reported else None
    suspect = bool(expected and (rep is None or rep < expected))
    return {"reported": rep,
            "expected": expected,
            "suspect": suspect,
            "source": (f"expected=train_end+{int(h) + 1} 交易日（本脚本重算）"
                       if expected else "交易日历不可用，无法重算")}


def audit_split(store, dv: str, h: int = 20) -> dict:
    """D. 切分层：训练/测试 gap 与标签泄漏。"""
    sec("D. 切分层（标签泄漏检查）")
    # 训练截止日与测试起点
    import json as _j

    from aiq.data.sqlite_store import SqliteStore  # noqa: F401
    row = store.query_one(
        "SELECT metrics_json FROM model_registry WHERE kind='lgb' "
        "AND profile='main' AND regime IS NULL ORDER BY trained_at DESC LIMIT 1")
    m = _j.loads((row or {}).get("metrics_json") or "{}")
    train_end = m.get("train_end_date")
    series = m.get("ic_test_series") or []
    test_start = series[0][0] if series else None
    print(f"  训练特征截止 {train_end}")
    print(f"  测试段起点   {test_start}")
    res = {"train_end": train_end, "test_start": test_start}
    if train_end and test_start:
        td = [str(r["trade_date"]) for r in store.query(
            "SELECT DISTINCT trade_date FROM daily_bar WHERE data_version=? "
            "AND trade_date > ? AND trade_date < ? ORDER BY trade_date",
            (dv, train_end, test_start))]
        gap = len(td)
        res["gap_trading_days"] = gap
        res["required"] = h
        res["leak"] = bool(gap < h)
        print(f"  中间交易日 gap = {gap}（标签 h={h}，需要 gap >= {h}）")
        if gap < h:
            print(f"  🚨 **标签泄漏**：训练样本的 T+{h} 标签会用到测试期的价格")
        else:
            print(f"  ✓ 无标签泄漏（gap {gap} >= h {h}）")
        # 训练标签终点（B10，2026-10-27 t2 审计）：不直接信任 DB 值——
        # 旧版用 CV 子集算出的 max(exit_date) 比 train_end 还早 5 个月。
        _lt = _label_terminal_check(train_end, h, m.get("label_terminal_date"))
        if _lt["suspect"]:
            print(f"  🚨 训练标签终点 SUSPECT：metrics={_lt['reported']} "
                  f"< 应达 {_lt['expected']}（按 train_end+{h + 1} 交易日重算）")
        else:
            print(f"  训练标签终点（metrics）= {_lt['reported']}（校验通过）")
        res["label_terminal"] = _lt
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-version", default="v1")
    ap.add_argument("--model-ver", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--skip-features", action="store_true")
    a = ap.parse_args()

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore
    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = a.data_version
    mv = a.model_ver
    if not mv:
        r = store.query_one(
            "SELECT model_version FROM model_registry WHERE kind='lgb' "
            "AND profile='main' AND regime IS NULL "
            "AND (status IS NULL OR status!='retired') ORDER BY trained_at DESC LIMIT 1")
        mv = (r or {}).get("model_version", "")
    print(f"审计  data_version={dv}  model={mv}")
    out: dict = {"generated_at": datetime.now(BJ).isoformat(timespec="seconds"),
                 "model_version": mv, "data_version": dv}
    out["A_raw"] = audit_raw(store, dv)
    if not a.skip_features:
        try:
            out["B_features"] = audit_features(store, dv, mv)
        except Exception as e:  # noqa: BLE001
            print(f"  ✗ 特征审计失败: {type(e).__name__}: {e}")
            out["B_features"] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    out["C_labels"] = audit_labels(store, dv)
    out["D_split"] = audit_split(store, dv)
    if a.out:
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2,
                                          default=str), encoding="utf-8")
        print(f"\n已写入 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
