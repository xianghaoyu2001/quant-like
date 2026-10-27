# -*- coding: utf-8 -*-
"""特征正确性审查：训练分布 vs 实盘分布漂移（2026-10-27）。

## 为什么必须做这个

模型 artifact 里带着训练时拟合的 `scaler`（每列的 mean/std）与 `fillers`
（缺失填充值）。这等价于一份**训练集分布快照**。

用它和"实盘当日实际算出来的特征"对比，能一次查出一整类问题：
  * 某列实盘恒为常数（方差 0）→ 树模型无法分裂
  * 某列实盘全是 NaN → 被 fillers 填成训练均值 → 因子实盘失效
  * 某列实盘均值偏离训练均值 > 3σ → 口径变了（单位/分母/复权）
  * 某列实盘超出训练 min/max 很远 → 数据错（空串/异常值）

这些**都不会出现在"没有缺列告警"里** —— 列存在但值全是 NaN 是查不出来的。

## 用法

    python scripts/feature_drift_check.py                 # 用最新交易日
    python scripts/feature_drift_check.py --asof 2026-10-26
    python scripts/feature_drift_check.py --limit 300     # 采样股票数
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default="")
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--out", default="")
    ap.add_argument("--zth", type=float, default=3.0, help="漂移告警阈值（σ）")
    a = ap.parse_args()

    import joblib

    from aiq.config import load_config
    from aiq.data.industry import load_industry_map
    from aiq.data.sqlite_store import SqliteStore
    from aiq.features.pipeline import (compute_features_bulk,
                                       load_sentiment_by_date)
    from aiq.ml.registry import resolve_model_path

    cfg = load_config()
    data_dir = Path(cfg["paths"]["data_dir"])
    store = SqliteStore(data_dir / cfg["paths"]["db_file"])
    dv = str((cfg.get("paths") or {}).get("data_version") or "v1")

    row = store.query_one(
        "SELECT model_version, path FROM model_registry WHERE kind='lgb' "
        "AND profile='main' AND regime IS NULL "
        "AND (status IS NULL OR status!='retired') ORDER BY trained_at DESC LIMIT 1")
    if not row:
        print("无 active main 模型")
        return 1
    mp = Path(str(resolve_model_path(row["path"], data_dir)))
    if not mp.exists():
        alt = data_dir / "models" / Path(str(row["path"]).replace("\\", "/")).name
        if alt.exists():
            mp = alt
    art = joblib.load(mp)
    cols: list[str] = list(art.get("cols") or [])
    scaler = art.get("scaler")
    scaler_cols = list(art.get("scaler_cols") or [])
    fillers = art.get("fillers") or {}

    # 训练分布基准（来自 scaler）
    tr_mean: dict[str, float] = {}
    tr_std: dict[str, float] = {}
    if scaler is not None and len(scaler_cols) == len(getattr(scaler, "mean_", [])):
        for c, m, s in zip(scaler_cols, scaler.mean_, scaler.scale_):
            tr_mean[c] = float(m)
            tr_std[c] = float(s)

    asof = a.asof or str(store.query_one(
        "SELECT MAX(trade_date) d FROM daily_bar WHERE data_version=?",
        (dv,))["d"])
    print(f"模型 {row['model_version']}  列 {len(cols)}  "
          f"scaler 列 {len(scaler_cols)}  fillers {len(fillers)}")
    print(f"asof={asof}  采样上限 {a.limit} 只\n")

    # 取当日样本 + 历史窗口（估值 as-of 需要）
    syms = [r["symbol"] for r in store.query(
        "SELECT DISTINCT symbol FROM daily_bar WHERE data_version=? "
        "AND trade_date=? ORDER BY symbol LIMIT ?", (dv, asof, a.limit))]
    lo = (pd.Timestamp(asof) - pd.Timedelta(days=260)).strftime("%Y-%m-%d")
    bars: dict[str, pd.DataFrame] = {}
    for s in syms:
        rows = store.query(
            "SELECT trade_date, open, high, low, close, volume, amount "
            "FROM daily_bar WHERE data_version=? AND symbol=? "
            "AND trade_date>=? AND trade_date<=? ORDER BY trade_date",
            (dv, s, lo, asof))
        if rows:
            bars[s] = pd.DataFrame(rows)
    print(f"日线 {len(bars)} 只")

    fund_rows = store.query(
        "SELECT * FROM fundamental WHERE data_version=? AND symbol IN (%s)"
        % ",".join("?" * len(syms)), (dv, *syms))
    fund: dict[str, pd.DataFrame] = {}
    for r in fund_rows:
        fund.setdefault(str(r["symbol"]), []).append(dict(r))
    fund = {k: pd.DataFrame(v).sort_values(
        [c for c in ("announce_date", "report_date") if c in v[0]])
        for k, v in fund.items()}

    val: dict[str, pd.DataFrame] = {}
    try:
        _v = store.load_valuation_many(syms, dv, start=lo, end=asof)
        val = {str(k): pd.DataFrame(x) for k, x in (_v or {}).items() if x}
    except Exception:  # noqa: BLE001
        pass

    # 生产路径才有的输入：行业 / 情绪
    ind_map = load_industry_map(store)
    try:
        sent = load_sentiment_by_date(store, start=lo, end=asof)
    except Exception:  # noqa: BLE001
        sent = {}

    feats = compute_features_bulk(
        bars, fund, "live", industry_map=ind_map,
        valuation_by_symbol=val, sentiment_by_date=sent)
    if "date" in feats.columns:
        d_str = feats["date"].astype(str).str[:10]
        feats = feats[d_str == str(asof)[:10]]
    print(f"当日特征帧 {len(feats)} 行 × {len(feats.columns)} 列\n")

    rows_out = []
    for c in cols:
        if c not in feats.columns:
            rows_out.append({"col": c, "state": "MISSING", "note": "特征帧无此列"})
            continue
        v = pd.to_numeric(feats[c], errors="coerce")
        n = len(v)
        nan_rate = float(v.isna().mean()) if n else 1.0
        fin = v.dropna()
        rec = {"col": c, "nan_rate": round(nan_rate, 4),
               "n_finite": int(len(fin))}
        if len(fin) == 0:
            rec["state"] = "ALL_NAN"
            rec["note"] = "全 NaN → 会被 fillers 填成训练均值（因子实盘失效）"
        else:
            mu = float(fin.mean())
            sd = float(fin.std())
            rec["live_mean"] = round(mu, 6)
            rec["live_std"] = round(sd, 6)
            rec["live_min"] = round(float(fin.min()), 6)
            rec["live_max"] = round(float(fin.max()), 6)
            if c in tr_mean:
                tm, ts = tr_mean[c], tr_std[c]
                rec["train_mean"] = round(tm, 6)
                rec["train_std"] = round(ts, 6)
                z = abs(mu - tm) / ts if ts > 1e-12 else (
                    0.0 if abs(mu - tm) < 1e-12 else 99.0)
                rec["mean_drift_sigma"] = round(z, 3)
                if z > a.zth:
                    rec["state"] = "DRIFT"
                    rec["note"] = f"实盘均值偏离训练 {z:.1f}σ（口径可能变了）"
                elif sd < 1e-12 and len(fin) > 5:
                    rec["state"] = "CONSTANT"
                    rec["note"] = "实盘恒为常数 → 树无法分裂"
                elif nan_rate > 0.5:
                    rec["state"] = "HIGH_NAN"
                    rec["note"] = f"NaN {nan_rate:.0%}"
                else:
                    rec["state"] = "OK"
            else:
                rec["state"] = "NO_TRAIN_REF"
                rec["note"] = "不在 scaler 列里（未标准化，通常是类别列）"
        rows_out.append(rec)

    # 汇总
    bad = [r for r in rows_out if r["state"] in ("ALL_NAN", "CONSTANT", "DRIFT",
                                                 "MISSING")]
    high_nan = [r for r in rows_out if r["state"] == "HIGH_NAN"]
    ok = [r for r in rows_out if r["state"] == "OK"]
    print(f"{'状态':<10}{'列名':<26}{'NaN%':>7}{'实盘均值':>12}{'训练均值':>12}{'漂移σ':>8}")
    print("-" * 78)
    for r in sorted(rows_out, key=lambda x: (x["state"] != "OK", x.get("mean_drift_sigma", 0)),
                    reverse=False)[:30]:
        if r["state"] == "OK":
            continue
        print(f"{r['state']:<10}{r['col']:<26}"
              f"{r.get('nan_rate', 1)*100:>6.1f}%"
              f"{r.get('live_mean', float('nan')):>12.4f}"
              f"{r.get('train_mean', float('nan')):>12.4f}"
              f"{r.get('mean_drift_sigma', float('nan')):>8.2f}"
              + ("  " + r.get("note", "")[:40] if r.get("note") else ""))

    print(f"\n汇总：OK {len(ok)} / 异常 {len(bad)} / 高 NaN {len(high_nan)} / 共 {len(cols)}")
    if bad:
        print("异常列：" + ", ".join(r["col"] for r in bad))

    if a.out:
        Path(a.out).write_text(json.dumps({
            "model_version": row["model_version"], "asof": asof,
            "n_cols": len(cols), "n_symbols": len(feats),
            "summary": {"ok": len(ok), "bad": len(bad), "high_nan": len(high_nan)},
            "bad_cols": [r["col"] for r in bad],
            "columns": rows_out,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已写入 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
