# -*- coding: utf-8 -*-
"""服务器自检：配置解析 / 数据可见性 / 关键模块可导入 / 因子列完整性。

在 Linux 服务器上跑（`python3 scripts/server_selfcheck.py`），用于在启动长时间
训练之前一次性确认环境，而不是等到跑到一半才炸。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> int:
    print("=" * 70)
    print("环境")
    print("=" * 70)
    print(f"  python      : {sys.version.split()[0]}")
    for m in ("numpy", "pandas", "lightgbm", "scipy", "sklearn"):
        try:
            mod = __import__(m)
            print(f"  {m:12s}: {getattr(mod, '__version__', '?')}")
        except Exception as e:  # noqa: BLE001
            print(f"  {m:12s}: 缺失 ({e})")
    print(f"  cpu count   : {os.cpu_count()}")
    print(f"  AIQ_CONFIG  : {os.environ.get('AIQ_CONFIG')}")

    print("\n" + "=" * 70)
    print("配置")
    print("=" * 70)
    from aiq.config import load_config
    cfg = load_config()
    data_dir = cfg["paths"]["data_dir"]
    db_file = cfg["paths"]["db_file"]
    db_path = Path(data_dir) / db_file
    print(f"  data_dir    : {data_dir}")
    print(f"  db          : {db_path}  存在={db_path.exists()} "
          f"大小={db_path.stat().st_size // 1024 // 1024 if db_path.exists() else 0}MB")
    ml = cfg.get("ml", {})
    for k in ("label_mode", "label_transform", "fit_labels", "horizons", "label_h",
              "label_industry_neutral", "n_seeds", "use_ranker",
              "sample_decay_halflife_days", "cv_folds", "train_years"):
        print(f"  ml.{k:26s}= {ml.get(k)}")
    lp = (cfg.get("ml") or {}).get("lgb_params") or {}
    print(f"  （lgb_params 在 ml 下，共 {len(lp)} 键）")
    for k in ("n_jobs", "learning_rate", "num_leaves", "early_stopping_rounds",
              "feature_fraction", "bagging_fraction", "lambda_l1", "lambda_l2",
              "n_estimators", "seed", "cat_smooth", "max_cat_threshold"):
        print(f"  lgb.{k:25s}= {lp.get(k)}")

    print("\n" + "=" * 70)
    print("数据")
    print("=" * 70)
    from aiq.data.sqlite_store import SqliteStore
    store = SqliteStore(db_path)
    dv = "v1"
    for dv_ in ("v1", "v2"):
        r = store.query_one(
            "SELECT COUNT(*) n, COUNT(DISTINCT symbol) s, MIN(trade_date) a, "
            "MAX(trade_date) b FROM daily_bar WHERE data_version=?", (dv_,))
        if r and r["n"]:
            print(f"  daily_bar[{dv_}]: {r['n']:,} 行 / {r['s']} 只 / {r['a']} ~ {r['b']}")
    for t in ("daily_valuation", "instrument", "fundamental", "fund_flow_daily",
              "limit_up_pool", "lhb_record"):
        try:
            n = store.query_one(f"SELECT COUNT(*) n FROM {t}")["n"]
            print(f"  {t:18s}: {n:,}")
        except Exception as e:  # noqa: BLE001
            print(f"  {t:18s}: ERR {e}")

    print("\n" + "=" * 70)
    print("模块")
    print("=" * 70)
    ok = True
    for mod in ("aiq.pipeline.train", "aiq.pipeline.cycle", "aiq.features.pipeline",
                "aiq.ml.lgb_model", "aiq.ml.labels", "aiq.ml.multi_horizon",
                "aiq.ml.meta_label", "aiq.ml.eval_holdout", "aiq.profiles"):
        try:
            __import__(mod)
            print(f"  {mod:28s} OK")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  {mod:28s} FAIL {type(e).__name__}: {e}")

    print("\n" + "=" * 70)
    print("特征列（从最近一次缓存或现算候选表推断）")
    print("=" * 70)
    cdir = Path(data_dir) / "cache"
    caches = sorted(cdir.glob("features_*.pkl"), key=lambda x: x.stat().st_mtime) \
        if cdir.exists() else []
    print(f"  cache 目录: {cdir}  已有 {len(caches)} 个缓存")
    for c in caches[-3:]:
        print(f"    {c.name}  {c.stat().st_size // 1024 // 1024}MB  "
              f"{__import__('datetime').datetime.fromtimestamp(c.stat().st_mtime):%Y-%m-%d %H:%M}")

    print("\n" + "=" * 70)
    print("结论:", "OK" if ok and db_path.exists() else "有问题，见上")
    print("=" * 70)
    return 0 if ok and db_path.exists() else 1


if __name__ == "__main__":
    sys.exit(main())
