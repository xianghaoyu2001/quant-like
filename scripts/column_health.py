# -*- coding: utf-8 -*-
"""逐列输入健康表：模型要求列 → 非空率 / 有限率 / 填充率 / 陈旧（2026-10-27）。

## 为什么必须做这个

Codex 联合验收 P0-2：`f_turnover` / `f_market_cap_log` 在 2026-10-26 全池 NaN，
而这两列在主 seed 里 gain 占 21.83%。旧系统只检查"有没有缺列"就认为正常 ——
**列存在但全 NaN 是查不出来的**。

本脚本对**当前候选池**实际跑一遍特征管线，逐列给出：
  required       模型 artifact 的 cols
  present        本次特征帧是否有该列
  nonnull_rate   非空率
  finite_rate    有限值率（排除 inf）
  filled_rate    会被训练填充值补全的比例（= 1 - finite_rate）
  stale_days     该列依赖的原始表距最新交易日的天数（可选，按列族推断）
  note           异常说明（全 NaN / 高填充率）

## 用法

    python scripts/column_health.py --limit 300 --out health.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BJ = timezone(timedelta(hours=8))

# 列 → 依赖的原始表（用于陈旧时间推断）
_SRC = {
    "daily_valuation": ("f_pe_ttm", "f_pb_mrq", "f_ps_ttm", "f_turnover",
                        "f_market_cap_log", "f_ev_ebitda", "f_peg"),
    "fund_flow_daily": ("f_main_net", "f_main_net_ratio", "f_super_large_net",
                        "f_large_net", "f_ind_flow_5", "f_ind_flow_20"),
    "sentiment": ("f_lhb_net", "f_lhb_buy"),
    "fundamental": ("f_roe", "f_revenue_yoy", "f_net_profit_yoy",
                    "f_gross_margin", "f_float_ratio"),
}


def _src_of(col: str) -> str:
    for src, cols in _SRC.items():
        if col in cols:
            return src
    return "daily_bar"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--out", default="")
    ap.add_argument("--asof", default="")
    a = ap.parse_args()

    import joblib

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore
    from aiq.data.industry import load_industry_map
    from aiq.features.pipeline import compute_features_bulk
    from aiq.ml.registry import resolve_model_path

    cfg = load_config()
    data_dir = Path(cfg["paths"]["data_dir"])
    store = SqliteStore(data_dir / cfg["paths"]["db_file"])
    dv = str((cfg.get("paths") or {}).get("data_version") or "v1")

    # 模型要求列
    row = store.query_one(
        "SELECT model_version, path FROM model_registry WHERE kind='lgb' "
        "AND profile='main' AND regime IS NULL "
        "AND (status IS NULL OR status!='retired') ORDER BY trained_at DESC "
        "LIMIT 1")
    if not row:
        print("无 active main 模型")
        return 1
    mp = Path(str(resolve_model_path(row["path"], data_dir)))
    if not mp.exists():
        alt = data_dir / "models" / Path(str(row["path"]).replace("\\", "/")).name
        if alt.exists():
            mp = alt
    art = joblib.load(mp)
    cols = [c for c in (art.get("cols") or [])]
    fillers = art.get("fillers") or {}

    asof = a.asof or str(store.query_one(
        "SELECT MAX(trade_date) d FROM daily_bar WHERE data_version=?",
        (dv,))["d"])
    print(f"模型 {row['model_version']}  要求 {len(cols)} 列")
    print(f"asof={asof}  data_version={dv}  采样上限 {a.limit} 只\n")

    # 取候选池样本 + 日线
    syms = [r["symbol"] for r in store.query(
        "SELECT DISTINCT symbol FROM daily_bar WHERE data_version=? "
        "AND trade_date=? ORDER BY symbol LIMIT ?", (dv, asof, a.limit))]
    lo = (pd.Timestamp(asof) - pd.Timedelta(days=200)).strftime("%Y-%m-%d")
    bars: dict[str, pd.DataFrame] = {}
    for s in syms:
        rows = store.query(
            "SELECT trade_date, open, high, low, close, volume, amount "
            "FROM daily_bar WHERE data_version=? AND symbol=? "
            "AND trade_date>=? AND trade_date<=? ORDER BY trade_date",
            (dv, s, lo, asof))
        if rows:
            bars[s] = pd.DataFrame(rows)
    print(f"日线样本 {len(bars)} 只")

    ind_map = load_industry_map(store)
    # 财务帧（compute_features_bulk 必需）
    fund_rows = store.query(
        "SELECT * FROM fundamental WHERE data_version=? AND symbol IN (%s)"
        % ",".join("?" * len(syms)), (dv, *syms))
    fund_by_symbol: dict[str, pd.DataFrame] = {}
    for r in fund_rows:
        fund_by_symbol.setdefault(str(r["symbol"]), []).append(dict(r))
    fund_by_symbol = {k: pd.DataFrame(v).sort_values(
        [c for c in ("announce_date", "report_date") if c in v[0]])
        for k, v in fund_by_symbol.items()}
    # 估值帧（P0-2 的关键：f_pe_ttm/f_pb_mrq/f_turnover/f_market_cap_log 来源）
    valuation_by_symbol: dict[str, pd.DataFrame] = {}
    try:
        _val = store.load_valuation_many(syms, dv, start=lo, end=asof)
        valuation_by_symbol = {str(k): pd.DataFrame(v)
                               for k, v in (_val or {}).items() if v}
    except Exception as _e:  # noqa: BLE001
        print(f"⚠ 估值加载失败: {_e}")
    print(f"估值帧 {len(valuation_by_symbol)} 只")
    feats = compute_features_bulk(bars, fund_by_symbol, "live",
                                  industry_map=ind_map,
                                  valuation_by_symbol=valuation_by_symbol)
    # 2026-10-27（对齐 Codex 方法）：**只看 asof 当天那一行**——实盘决策用的就是
    # 这一行。统计整个历史窗口会掩盖"最新交易日整列缺失"（历史日有值、
    # 当天无值 → 平均覆盖率仍高）。Codex 的隔离复现正是按 2026-10-26 当天的
    # 5,524 只统计，得出 f_turnover/f_market_cap_log 为 0。
    _all_rows = len(feats)
    if "date" in feats.columns:
        _dstr = feats["date"].astype(str).str[:10]
        feats_live = feats[_dstr == str(asof)[:10]]
        if len(feats_live) == 0:
            print(f"⚠ 特征帧无 asof={asof} 行（最后日期 {_dstr.max()}），"
                  f"退回全窗口统计")
            feats_live = feats
    else:
        feats_live = feats
    print(f"特征帧 {_all_rows} 行 × {len(feats.columns)} 列；"
          f"**asof 当日 {len(feats_live)} 行**（健康率按当日行统计）\n")
    feats = feats_live

    # 最新原始表日期（用于陈旧推断）
    stale = {}
    for t, col in (("daily_valuation", "trade_date"),
                   ("fund_flow_daily", "trade_date"),
                   ("lhb_record", "trade_date"),
                   ("fundamental", "report_date")):
        try:
            mx = store.query_one(
                f"SELECT MAX({col}) d FROM {t}") or {}
            stale[t] = str(mx.get("d") or "")
        except Exception:  # noqa: BLE001
            stale[t] = ""

    rows_out = []
    for c in cols:
        if c not in feats.columns:
            rows_out.append({"required": c, "present": False, "nonnull_rate": 0.0,
                             "finite_rate": 0.0, "filled_rate": 1.0,
                             "source": _src_of(c), "note": "列不存在"})
            continue
        s = pd.to_numeric(feats[c], errors="coerce")
        n = len(s)
        nonnull = float(s.notna().mean())
        finite = float(np.isfinite(s.to_numpy(dtype="float64")).mean())
        src = _src_of(c)
        sd = ""
        if stale.get(src):
            try:
                sd = (pd.Timestamp(asof) - pd.Timestamp(stale[src])).days
            except Exception:  # noqa: BLE001
                sd = ""
        note = ""
        if nonnull == 0:
            if c.startswith(("f_ind_", "f_mkt_", "f_cu_")):
                note = ("需 FeatureStage 构建行业/市场状态（本脚本未注入；"
                        "生产实际会构建）")
            else:
                note = "**全池 NaN**"
        elif finite < 0.5:
            note = f"有限率仅 {finite:.1%}"
        rows_out.append({
            "required": c, "present": True,
            "nonnull_rate": round(nonnull, 6),
            "finite_rate": round(finite, 6),
            "filled_rate": round(1.0 - finite, 6),
            "filler": (None if c not in fillers else round(float(fillers[c]), 6)),
            "source": src, "src_latest_date": stale.get(src, ""),
            "stale_days": sd, "note": note,
        })

    # 汇总
    bad = [r for r in rows_out if r["present"] and r["finite_rate"] == 0]
    low = [r for r in rows_out if r["present"] and 0 < r["finite_rate"] < 0.5]
    miss = [r for r in rows_out if not r["present"]]
    print(f"{'列名':<26} {'非空%':>7} {'有限%':>7} {'填充%':>7} {'源':<16} {'陈旧天':>6}  备注")
    print("-" * 92)
    for r in sorted(rows_out, key=lambda x: (x["finite_rate"], x["required"])):
        if r["present"]:
            print(f"{r['required']:<26} {r['nonnull_rate']*100:>6.1f}% "
                  f"{r['finite_rate']*100:>6.1f}% {r['filled_rate']*100:>6.1f}% "
                  f"{r['source']:<16} {str(r['stale_days']):>6}  {r['note']}")
        else:
            print(f"{r['required']:<26} {'-':>7} {'-':>7} {'100.0%':>7} "
                  f"{r['source']:<16} {'':>6}  {r['note']}")
    print(f"\n汇总：全 NaN {len(bad)} 列 / 有限率<50% {len(low)} 列 / 列缺失 {len(miss)} 列"
          f"（共 {len(cols)} 列）")
    if bad:
        print("全 NaN 列：" + ", ".join(r["required"] for r in bad))

    if a.out:
        Path(a.out).write_text(json.dumps({
            "generated_at": datetime.now(BJ).isoformat(timespec="seconds"),
            "model_version": row["model_version"],
            "asof": asof, "data_version": dv,
            "n_symbols_sampled": len(bars),
            "n_required_cols": len(cols),
            "columns": rows_out,
            "all_nan": [r["required"] for r in bad],
            "low_finite": [r["required"] for r in low],
            "missing": [r["required"] for r in miss],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已写入 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
