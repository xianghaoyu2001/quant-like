# -*- coding: utf-8 -*-
"""分轨重训（2026-10-22）：按板块双轨各训一个模型。

用法：
    # 生产库（必须注入环境变量，否则会读到开发库）
    $env:AIQ_CONFIG='E:\\aiq-portable\\config\\config.yaml'
    $env:AIQ_ENV='E:\\aiq-portable\\.env'
    python scripts/retrain_profiles.py                # 两轨都训
    python scripts/retrain_profiles.py --only star    # 只训科创板
    python scripts/retrain_profiles.py --end 2026-10-22 --start 2021-01-01

设计说明：
- 每个轨调用 `run_training(cfg, profile=<track>, boards=<track boards>)`；
  特征在**并集**上只建一次（train.py 内部实现），两轨共用缓存，第二轨快。
- 训练是重作业，串行执行（16GB 机器并行必 OOM）。
- 任一轨失败不阻塞另一轨；最终打印每轨的 model_version / ic_test / 质量门结果。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="只训某个轨（star/main）")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    args = ap.parse_args()

    from aiq.config import load_config
    from aiq.ml.multi_horizon import horizons_from_config, train_multi_horizon
    from aiq.pipeline.train import run_training
    from aiq.profiles import profile_names, profile_spec

    cfg = load_config()
    data_dir = cfg["paths"]["data_dir"]
    print(f"数据目录: {data_dir}")
    _hz = horizons_from_config(cfg)
    print(f"多周期 horizons: {_hz}"
          f"{'（>1 → 走 train_multi_horizon，推理做横截面 rank 平均）' if len(_hz) > 1 else '（单周期）'}")
    names = profile_names(cfg)
    if args.only:
        names = [n for n in names if n == args.only]
        if not names:
            print(f"未知轨 {args.only}")
            return 2

    results: dict[str, dict] = {}
    for n in names:
        spec = profile_spec(cfg, n)
        boards = [str(b) for b in (spec.get("boards") or [])]
        label = spec.get("label") or n
        print("\n" + "=" * 72)
        print(f"开始训练轨 {n}（{label}）boards={boards}")
        print("=" * 72, flush=True)
        t0 = time.time()
        try:
            if len(_hz) > 1:
                res = train_multi_horizon(cfg, profile=n, boards=boards or None,
                                          horizons=_hz,
                                          start=args.start, end=args.end)
                dt = time.time() - t0
                results[n] = {"multi_horizon": res, "seconds": round(dt, 1), "ok": True}
                print(f"\n[OK] 轨 {n} 多周期训练完成 用时 {dt/60:.1f} 分钟\n"
                      f"     versions={res.get('versions')}\n"
                      f"     combo_ic_test={res.get('combo_ic_test')} "
                      f"combo_icir={res.get('combo_icir_test')}\n"
                      f"     member_ic_vs_primary={res.get('member_ic_vs_primary')}\n"
                      f"     score_corr={res.get('score_corr')} failed={res.get('failed')}",
                      flush=True)
            else:
                ver = run_training(cfg, start=args.start, end=args.end,
                                   profile=n, boards=boards or None)
                dt = time.time() - t0
                results[n] = {"model_version": ver, "seconds": round(dt, 1), "ok": True}
                print(f"\n[OK] 轨 {n} 训练完成 model_version={ver} 用时 {dt/60:.1f} 分钟",
                      flush=True)
        except Exception as e:  # noqa: BLE001
            results[n] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            print(f"\n[FAIL] 轨 {n} 训练失败: {e}", flush=True)
            traceback.print_exc()

    print("\n" + "=" * 72)
    print("汇总")
    print("=" * 72)
    print(json.dumps(results, ensure_ascii=False, indent=2))

    # 训练完把每轨注册模型的指标打印出来（便于人工判断是否值得上线）
    try:
        from aiq.data.sqlite_store import SqliteStore
        store = SqliteStore(Path(data_dir) / cfg["paths"]["db_file"])
        for n in names:
            row = store.query_one(
                "SELECT model_version, trained_at, train_end_date, metrics_json "
                "FROM model_registry WHERE kind='lgb' AND profile=? "
                "ORDER BY trained_at DESC LIMIT 1", (n,))
            if not row:
                print(f"  {n}: 未找到注册模型")
                continue
            m = {}
            try:
                m = json.loads(row["metrics_json"] or "{}")
            except Exception:  # noqa: BLE001
                pass
            keys = ("ic_valid", "icir_valid", "ic_test", "icir_test", "test_days",
                    "auc_y_buy", "best_iteration", "n_features", "degenerate",
                    "target_col", "label_min_group", "median_group")
            show = {k: m.get(k) for k in keys if k in m}
            print(f"  {n}: {row['model_version']} train_end={row['train_end_date']}")
            print(f"      {show}")
    except Exception as e:  # noqa: BLE001
        print("  指标读取失败:", e)
    return 0 if all(r.get("ok") for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
