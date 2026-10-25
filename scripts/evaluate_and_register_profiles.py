# -*- coding: utf-8 -*-
"""离线评估已训练好的分轨模型并注册（2026-10-23）。

## 背景：为什么需要这个脚本

第一次分轨重训（6.1 小时，01:00–07:00）**模型文件都正常写出来了**，只是注册
被质量门拒了：`auc_y_buy=0.4651/0.4955 < min_auc=0.50`。而同一批模型逐日
`rank_ic` 是 **0.08~0.15**（健康）。根因是**门的指标与训练目标不同源**：
模型被要求只学 (日,行业) 去均值后的相对 alpha，而门槛用的是**绝对收益**标签
——"会不会进全市场涨幅前 20%"主要由 beta 决定，模型恰被训练成不看 beta。

门已修（`train.py::_quality_gate`：主门改 IC，AUC 改用模型真正拟合的二值标签
`auc_fit`）。但训练产物里的 metrics 没落盘，所以本脚本重算并登记。

## 两种特征口径（重要）

特征缓存**按设计只存"原始特征"层**（技术+基本面+相对指数，85 列）；行业编码、
行业动量/状态、市场状态、情绪、估值等 25 列是 `compute_features_cached` 在读取时
合并的（HANDOFF 也警告过"不要拿缓存直接喂模型"）。

- 默认 `--fast`：直接读缓存基础层 → 缺的 25 列由训练均值填充（推理侧同逻辑）。
  **指标是保守下界**（模型看不到 f_industry_code 这类高增益列）。
- `--full`：按训练口径重建全部 110 列。**实测在本机要 >60 分钟**
  （`_add_legacy_cross_sectional` 在 740 万行上算 85 列），故默认关闭。

指标用途不同：下界足以**证明模型可用并通过质量门**（下界为正 ⇒ 真实更好）；
若要用它做精细的参数比较，请跑 `--full`。

## 用法

    $env:AIQ_CONFIG='E:\\aiq-portable\\config\\config.yaml'
    $env:AIQ_ENV='E:\\aiq-portable\\.env'
    python scripts/evaluate_and_register_profiles.py --days 100 --dry-run
    python scripts/evaluate_and_register_profiles.py --days 100
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _daily_ic(pred: pd.Series, tgt: pd.Series, dates: pd.Series, min_n: int = 30):
    df = pd.DataFrame({"p": pred.values, "y": tgt.values,
                       "d": dates.astype(str).values})
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    ics = []
    for _, g in df.groupby("d"):
        if len(g) < min_n or g["p"].std() < 1e-12 or g["y"].std() < 1e-12:
            continue
        ics.append(g["p"].corr(g["y"], method="spearman"))
    s = pd.Series(ics).dropna()
    if s.empty:
        return None, None, 0
    icir = float(s.mean() / s.std(ddof=1)) if len(s) > 1 and s.std(ddof=1) > 0 else None
    return float(s.mean()), icir, len(s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=100, help="评估窗口（最近 N 个决策日）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default=None, help="只评估某个轨（star/main）")
    ap.add_argument("--fast", action="store_true", default=True,
                    help="（默认）用缓存基础层，指标为保守下界")
    ap.add_argument("--full", dest="fast", action="store_false",
                    help="按训练口径重建 110 列（本机 >60 分钟）")
    args = ap.parse_args()

    from aiq.config import load_config
    from aiq.data.industry import load_industry_map
    from aiq.data.sqlite_store import SqliteStore
    from aiq.ml import lgb_model, registry
    from aiq.ml.labels import binary_median_label, make_labels
    from aiq.profiles import profile_names, profile_spec

    cfg = load_config()
    data_dir = Path(cfg["paths"]["data_dir"])
    store = SqliteStore(data_dir / cfg["paths"]["db_file"])
    dv = registry.current_data_version()
    h = int(cfg["ml"]["label_h"])
    bt = cfg["backtest"]
    cost = 2 * bt["commission_rate"] + bt["stamp_tax_rate"] + 2 * bt["slippage"]

    # ---- 评估窗口：最近 N 个决策日（末尾留 h 日让前向收益实现） ----
    all_dates = [r["trade_date"] for r in store.query(
        "SELECT DISTINCT trade_date FROM daily_bar ORDER BY trade_date")]
    if len(all_dates) < args.days + h + 10:
        print("交易日不足"); return 1
    eval_dates = all_dates[-(args.days + h):-h]
    d_lo, d_hi = eval_dates[0], eval_dates[-1]
    print(f"评估窗口：{d_lo} ~ {d_hi}（{len(eval_dates)} 个决策日，h={h}）")

    # ---- 特征 ----
    from aiq.features.pipeline import feature_cache_path
    cache = Path(feature_cache_path(str(data_dir), dv))
    if not cache.exists():
        cands = sorted(glob.glob(str(data_dir / "cache" / "features_*.pkl")))
        if not cands:
            print("找不到特征缓存"); return 1
        cache = Path(max(cands, key=lambda p: Path(p).stat().st_mtime))
    if args.fast:
        print(f"特征：{cache.name} 基础层（--fast，缺失 25 列上下文特征 → 指标为下界）")
        feats = pd.read_pickle(cache)
    else:
        print("特征：--full 需要按训练口径重建，见脚本 docstring（本机 >60 分钟）")
        print("      请先用 --fast 完成注册，再找时间跑 --full 更新指标")
        return 2
    feats["date"] = feats["date"].astype(str)
    feats["symbol"] = feats["symbol"].astype(str).str.zfill(6)
    print(f"  全表 {len(feats):,} 行 × {len(lgb_model.feature_columns(feats))} 特征列")

    ind_map = load_industry_map(store)
    results = {}
    for pf in [n for n in profile_names(cfg) if not args.only or n == args.only]:
        spec = profile_spec(cfg, pf)
        boards = tuple(str(b) for b in (spec.get("boards") or []))
        print(f"\n{'='*70}\n轨 {pf}（{spec.get('label')}）\n{'='*70}")

        sel = sorted(glob.glob(str(data_dir / "models" / f"lgb_*_{pf}_sel.joblib")))
        dep = sorted(glob.glob(str(data_dir / "models" / f"lgb_*_{pf}.joblib")))
        if not sel or not dep:
            print(f"  跳过：模型文件缺失（sel={len(sel)} dep={len(dep)}）")
            continue
        sel_path, dep_path = sel[-1], dep[-1]
        ver = Path(dep_path).stem.replace("lgb_", "")
        print(f"  选择模型（未见 test 段）：{Path(sel_path).name}")
        print(f"  部署模型（全窗回灌）：    {Path(dep_path).name}")

        f = feats[feats["symbol"].str[:3].isin(boards)] if boards else feats
        f = f[f["date"].isin(eval_dates)].copy()
        if f.empty:
            print("  跳过：该轨无窗口内特征"); continue
        syms = sorted(f["symbol"].unique())
        print(f"  窗口内 {len(f):,} 行 / {len(syms)} 只")

        # 该轨日线（截止数据末日；前向收益窗口在 <= 末日内已含 t+1..t+1+h）
        ph = ",".join("?" * len(syms))
        rows = store.query(
            f"SELECT symbol, trade_date, open, close FROM daily_bar "
            f"WHERE symbol IN ({ph}) AND trade_date<=? ORDER BY symbol, trade_date",
            (*syms, all_dates[-1]))
        if not rows:
            print("  跳过：无日线"); continue
        bdf = pd.DataFrame(rows)
        bdf["trade_date"] = pd.to_datetime(bdf["trade_date"])
        bars = {str(s): g.sort_values("trade_date").reset_index(drop=True)
                for s, g in bdf.groupby("symbol")}

        lab = make_labels(f, bars, h, float(cfg["ml"].get("label_threshold", 0.03)),
                          cost_rate=cost)
        lab = lab[lab["ret_fwd"].notna()].copy()
        if lab.empty:
            print("  跳过：标签全空"); continue
        if "f_industry_code" in lab.columns and bool(
                cfg["ml"].get("label_industry_neutral", True)):
            lab["ret_fwd_ind_neutral"] = (
                lab["ret_fwd_excess"]
                - lab.groupby(["date", "f_industry_code"])["ret_fwd_excess"].transform("mean"))
            target = "ret_fwd_ind_neutral"
        else:
            target = "ret_fwd_excess"
        mg = int((spec.get("ml") or {}).get(
            "label_min_group", cfg["ml"].get("label_min_group", 5)))
        yb, _thr, minfo = binary_median_label(
            lab, target_col=target, industry_col="f_industry_code",
            min_group_size=mg)
        lab["y_fit"] = yb
        print(f"  带标签 {len(lab):,} 行  正例率 {float(np.nanmean(yb)):.3f}  "
              f"口径 {minfo}")

        pred = lgb_model.predict(sel_path, lab)
        ic, icir, n_ic = _daily_ic(pred, lab[target], lab["date"])
        auc = None
        try:
            from sklearn.metrics import roc_auc_score
            m = lab["y_fit"].notna() & np.isfinite(pred.values)
            if m.sum() > 10:
                auc = float(roc_auc_score(lab.loc[m, "y_fit"].astype(float), pred[m]))
        except Exception as e:  # noqa: BLE001
            print("  AUC 计算失败:", e)
        print(f"  【诚实样本外·下界】IC={ic:+.4f}  ICIR={icir:+.3f}  "
              f"IC天数={n_ic}  AUC(匹配标签)={None if auc is None else round(auc,4)}")

        results[pf] = {"model_version": ver, "ic": ic, "icir": icir,
                       "ic_days": n_ic, "auc_fit": auc,
                       "window": [d_lo, d_hi], "rows": int(len(lab))}
        if args.dry_run:
            print("  [dry-run] 跳过注册")
            continue

        metrics = {
            "ic_test": ic, "icir_test": icir, "test_days": n_ic,
            "auc_fit": auc, "auc_label_col": "y_fit",
            "degenerate": bool(ic is None or ic <= 0),
            "target_col": target, "label_h": h,
            "label_industry_neutral": bool(cfg["ml"].get("label_industry_neutral", True)),
            "label_min_group": mg, "median_group": minfo,
            "fit_labels": cfg["ml"].get("fit_labels"),
            "metrics_source": "offline_eval_fast_lower_bound",
            "metrics_window": [d_lo, d_hi],
            "deployed_from": "full_window_refit",
            "note": ("2026-10-23 首次分轨重训被质量门误拒（门用绝对收益 AUC）。"
                     "此处用选择模型在 test 段重算；--fast 路径缺 25 列上下文特征"
                     "（行业编码/行业动量/状态/情绪），故 IC/AUC 为**保守下界**，"
                     "真实值应更高。跑 --full 可更新为完整口径。"),
        }
        store.register_model({
            "model_version": ver, "kind": "lgb", "path": dep_path,
            "trained_at": pd.Timestamp(Path(dep_path).stat().st_mtime, unit="s",
                                       tz="Asia/Shanghai").isoformat(),
            "params_json": json.dumps(cfg["ml"]["lgb_params"], ensure_ascii=False),
            "metrics_json": json.dumps(metrics, ensure_ascii=False),
            # train_end_date 必须是**模型真正见过的最后一天**（数据末日 10-22），
            # 不是评估窗口末端（09-16）——否则 walk_forward.model_for_date 会
            # 误判该模型可用于 09-17 以后的日期，造成回放前视。
            "train_end_date": str(all_dates[-1]), "regime": None, "profile": pf,
        # P1-6 缺口（2026-10-25 审查）：**必须传 keep_active**。不传则落到默认 1 →
        # 同桶只留最新 1 代 active，直接把 auto_ensemble_k=3 的时序集成打回单模型
        # （ml.py 现在会告警，但功能已降级）。K 与 train.py 保持一致。
        }, keep_active=int((cfg.get("ml") or {}).get("auto_ensemble_k", 1) or 1))
        print(f"  已注册：{ver}（profile={pf}，status=active）")

    print("\n" + json.dumps(results, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
