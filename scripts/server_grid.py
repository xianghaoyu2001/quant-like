# -*- coding: utf-8 -*-
"""服务器实验网格：用配置覆盖跑单个训练变体，结果落 JSON（可并行）。

设计目标（2026-10-23，服务器 64 核 / 251GB）：
- **不改核心代码**：所有变量都通过现有配置键覆盖（`ml.n_seeds`、
  `lgb_params.early_stopping_rounds`、`ml.label_mode`、`ml.label_industry_neutral`…）
- 每次调用只跑**一个**变体，由外层并行调度（8 个并发 × 8 线程）；
  特征缓存由独立预热任务先建好，避免并发重复构建（那是 1 小时级的坑）。
- 结果写 `results/<track>__<name>.json`，含全部 metrics + 关键派生指标
  （best_iteration 种子间极差、seed 预测一致性）。

用法：
    python scripts/server_grid.py --track main --name base \
        --set ml.n_seeds=3 --set lgb_params.early_stopping_rounds=300
    python scripts/server_grid.py --track star --name tb \
        --set ml.label_mode=triple_barrier
    python scripts/server_grid.py --track main --name mh --multi-horizon --set ml.horizons=[5,10,20]
    python scripts/server_grid.py --track main --name base --prebuild-cache   # 只建缓存

`--set` 支持点路径与 YAML 值（`3` / `true` / `[5,10,20]` / `triple_barrier`）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _coerce(raw: str):
    """把命令行字符串转成 python 值（YAML 风格）。"""
    s = raw.strip()
    try:
        import yaml
        return yaml.safe_load(s)
    except Exception:  # noqa: BLE001
        return s


def _apply(cfg: dict, dotted: str, value) -> None:
    """按点路径写入 cfg（中间层不存在则创建 dict）。"""
    keys = dotted.split(".")
    cur = cfg
    for k in keys[:-1]:
        nxt = cur.get(k)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[k] = nxt
        cur = nxt
    cur[keys[-1]] = value


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", required=True, choices=["star", "main", "all"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--multi-horizon", action="store_true",
                    help="走 train_multi_horizon（ml.horizons 需 >1）")
    ap.add_argument("--prebuild-cache", action="store_true",
                    help="只构建特征缓存后退出（预热，避免并发重复构建）")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    # 单实验线程数：64 核跑 8 个并发 → 每个 8 线程。可用 AIQ_THREADS 覆盖。
    _threads = int(os.environ.get("AIQ_THREADS", "8") or 8)

    from aiq.config import load_config
    from aiq.profiles import profile_spec

    cfg = load_config()
    for kv in args.set:
        if "=" not in kv:
            print(f"[skip] 非法覆盖（缺 '='）: {kv}")
            continue
        k, v = kv.split("=", 1)
        _apply(cfg, k.strip(), _coerce(v))
    # 统一限制 LightGBM 线程数（否则 8 个进程各吃满 64 核 → 严重超订）。
    # ⚠️ 键名必须是 `ml.lgb_params.n_jobs`：
    #   ① 层级：train.py 读 `cfg["ml"]["lgb_params"]`（不是顶层 lgb_params）；
    #   ② 名字：schema LgbParams 的字段是 `n_jobs`，写 `num_threads` 会被
    #      pydantic 当未知字段丢弃 → 静默不生效（2026-10-23 自检发现）。
    cfg.setdefault("ml", {}).setdefault("lgb_params", {})["n_jobs"] = _threads

    track = args.track
    # 联合训练（2026-10-23 用户提问引出）：--track all → profile=None、不过滤板块，
    # 用两个股票池的全部数据训练**一个**模型，用于检验"科创数据能否借用主板的"。
    # 跨轨迁移实测：主板模型在科创股票上保住 83.6% 的 IC、科创模型在主板保住 92.7%
    # → 因子结构高度共享，但科创自轨模型仍比跨轨好 20%，所以必须实测而非推断。
    if track == "all":
        _profile = None
        boards = None
    else:
        _profile = track
        # 2026-10-26 用户决策：**全 A 股训练，再筛出可交易板块**（方案 A）。
        # 旧实现把训练板块绑到 profiles.<track>.boards —— 用户把交易池收窄到纯主板后，
        # 训练样本会跟着掉 40%（628 万行 -> 380 万行），且 25% 的行业组内不足 5 只，
        # 行业中性标签会退化成全市场中位数。用户明确要求"全 A 股训练然后分出来"。
        # 现改为：训练板块由 ml.train_boards 独立控制（缺省空 = 全 A 股），
        # 与 profiles.<track>.boards（交易池）彻底解耦。
        _train_boards = (cfg.get("ml") or {}).get("train_boards")
        if _train_boards:
            boards = [str(b) for b in _train_boards]
        else:
            boards = None      # None = 不过滤板块 = 全 A 股训练

    print(f"[grid] track={track} name={args.name} threads={_threads}")
    print(f"[grid] 覆盖: {args.set}")
    print(f"[grid] ml.label_mode={cfg.get('ml', {}).get('label_mode')} "
          f"n_seeds={cfg.get('ml', {}).get('n_seeds')} "
          f"horizons={cfg.get('ml', {}).get('horizons')} "
          f"lmg={cfg.get('ml', {}).get('label_min_group')} "
          f"ind_neutral={cfg.get('ml', {}).get('label_industry_neutral')}", flush=True)

    t0 = time.time()
    try:
        if args.prebuild_cache:
            from aiq.features.pipeline import compute_features_cached
            feats = compute_features_cached(cfg)
            dt = time.time() - t0
            res = {"track": track, "name": "prebuild",
                   "rows": int(len(feats)), "n_cols": int(feats.shape[1]),
                   "seconds": round(dt, 1)}
            print(f"[grid] 缓存预热完成 rows={len(feats):,} cols={feats.shape[1]} "
                  f"{dt/60:.1f} 分钟")
        elif args.multi_horizon:
            from aiq.ml.multi_horizon import horizons_from_config, train_multi_horizon
            _hz = horizons_from_config(cfg)
            if len(_hz) < 2:
                raise SystemExit(f"--multi-horizon 需要 ml.horizons 至少 2 个周期，当前 {_hz}")
            out = train_multi_horizon(cfg, profile=_profile, boards=boards, horizons=_hz)
            res = {"track": track, "name": args.name, "mode": "multi_horizon",
                   "horizons": _hz, "result": out, "seconds": round(time.time() - t0, 1)}
        else:
            from aiq.pipeline.train import run_training
            ver = run_training(cfg, profile=_profile, boards=boards)
            # 三种"没有真跑"的情况都必须**不写结果文件**，否则批量调度看到
            # results/<track>__<name>.json 存在就永久跳过该变体：
            #   ① None —— 内部提前返回
            #   ② "skipped_busy_train" —— `@exclusive("train")` 锁被占用时返回
            #      的**非空字符串**（2026-10-23 实测：14 个变体因此写出空壳
            #      JSON、seconds=1.4、metrics={}，整个矩阵差点永远不跑）
            #   ③ "skipped_degenerate" —— 全部模型被质量门拒绝
            if (not ver) or str(ver).startswith("skipped"):
                print(f"[grid][SKIP] 训练未真正执行（ver={ver!r}）——不写结果文件",
                      flush=True)
                return 3
            from aiq.ml.registry import resolve_model_path
            from aiq.data.sqlite_store import SqliteStore
            store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
            row = store.query_one(
                "SELECT model_version, train_end_date, metrics_json, path "
                "FROM model_registry WHERE model_version=?", (ver,))
            metrics = json.loads(row["metrics_json"]) if row and row["metrics_json"] else {}
            _bp = metrics.get("best_iteration_by_seed") or []
            res = {
                "track": track, "name": args.name, "mode": "single",
                "model_version": ver,
                "model_path": resolve_model_path(row["path"] if row else None,
                                                 cfg["paths"]["data_dir"]),
                "train_end_date": row["train_end_date"] if row else None,
                "metrics": metrics,
                # 派生：种子间树数极差（相对中位数的比例）——稳定性核心指标
                "bi_spread_abs": (max(_bp) - min(_bp)) if len(_bp) > 1 else 0,
                "bi_spread_rel": ((max(_bp) - min(_bp)) / max(np_median(_bp), 1)
                                  if len(_bp) > 1 else 0.0),
                "seconds": round(time.time() - t0, 1),
                "overrides": args.set,
            }
    except Exception as e:  # noqa: BLE001
        res = {"track": track, "name": args.name, "error": f"{type(e).__name__}: {e}",
               "traceback": traceback.format_exc()[-2000:],
               "seconds": round(time.time() - t0, 1), "overrides": args.set}
        print(f"[grid][FAIL] {e}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{track}__{args.name}.json"
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[grid] 写入 {out_path}  用时 {res.get('seconds')}s")
    if "metrics" in res:
        m = res["metrics"]
        print(f"[grid] ic_test={m.get('ic_test')} icir_test={m.get('icir_test')} "
              f"auc_fit={m.get('auc_fit')} best_iter={m.get('best_iteration_by_seed')} "
              f"spread_rel={res['bi_spread_rel']:.2f}")
    return 0 if "error" not in res else 1


def np_median(xs):
    ys = sorted(float(x) for x in xs)
    n = len(ys)
    if not n:
        return 0.0
    return ys[n // 2] if n % 2 else 0.5 * (ys[n // 2 - 1] + ys[n // 2])


if __name__ == "__main__":
    sys.exit(main())
