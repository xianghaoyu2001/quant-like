# -*- coding: utf-8 -*-
"""部署后验证：注册表 / 文件 / 种子 / 契约版本 / 集成组成（2026-10-26）。

## 为什么需要

部署是**三处状态**同时变更：`data/models/*.joblib`（工件）、`model_registry`
（元数据）、以及运行中的调度器（进程内缓存）。任何一处没对上，生产就会静默
降级：

  - 只拷工件不写注册表 → `latest_model` 看不到它
  - 只写注册表不拷工件 → `resolve_model_path` 找不到文件
  - 漏拷 `_seed1/_seed2` → `n_seeds=3` 的模型只加载 1 个种子（静默降级，
    2026-10-26 审计 P0-1 实测保留率只有 56%）
  - 旧契约模型没退役 → 时序集成把它们选进来，喂新公式的特征

## 检查项

1. main 轨 active 模型清单（数量、版本、train_end）
2. 每个模型：主文件 + `_seed1/_seed2` 是否存在
3. 每个模型：artifact 里的 `feature_contract_version` 是否等于当前契约
4. 模拟自动集成的过滤逻辑，看最终会选哪几个
5. 若指定 `--expect N`，数量不符则非零退出（CI/上线前用）

## 用法

    python scripts/verify_deployment.py
    python scripts/verify_deployment.py --expect 3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect", type=int, default=0,
                    help="期望的 main active 模型数（0=不校验）")
    ap.add_argument("--profile", default="main")
    ap.add_argument("--require-ensemble", action="store_true",
                    help="成员不足 2 个时判失败（默认只告警）")
    a = ap.parse_args()

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore
    # 2026-10-26：训练机上的源码可能尚未含该常量（版本门是后加的），
    # 此时用已知值兜底——校验的目的正是**发现**这种不同步。
    try:
        from aiq.features.pipeline import FEATURE_CONTRACT_VERSION as CUR_CV
    except ImportError:
        CUR_CV = "2026-10-26"
        print("⚠ 本机源码无 FEATURE_CONTRACT_VERSION，使用已知值做校验")
    from aiq.ml import registry
    from aiq.ml.registry import resolve_model_path

    cfg = load_config()
    data_dir = Path(cfg["paths"]["data_dir"])
    models_dir = data_dir / "models"
    store = SqliteStore(data_dir / cfg["paths"]["db_file"])
    cur_dv = registry.current_data_version()

    print(f"数据目录: {data_dir}")
    print(f"当前 data_version: {cur_dv}   特征契约版本: {CUR_CV}\n")

    rows = list(store.query(
        "SELECT model_version, path, trained_at, train_end_date, metrics_json "
        "FROM model_registry WHERE kind='lgb' AND profile=? AND regime IS NULL "
        "AND (status IS NULL OR status!='retired') "
        "ORDER BY trained_at DESC", (a.profile,)))

    print(f"=== {a.profile} 轨 active 模型 {len(rows)} 个 ===")
    problems: list[str] = []
    kept: list[str] = []
    for r in rows:
        ver = r["model_version"]
        m = {}
        try:
            m = json.loads(r["metrics_json"] or "{}")
        except Exception:  # noqa: BLE001
            pass
        p = Path(str(resolve_model_path(r["path"], data_dir)))
        if not p.exists():
            alt = models_dir / Path(str(r["path"]).replace("\\", "/")).name
            p = alt
        exists = p.exists()
        seeds = []
        for k in (1, 2):
            sp = p.with_name(p.stem + f"_seed{k}" + p.suffix)
            seeds.append(sp.exists())
        cv = m.get("feature_contract_version")
        cv_ok = str(cv) == str(CUR_CV) if cv else None
        dv = m.get("data_version")
        dv_ok = (str(dv) == str(cur_dv)) if dv else None

        flags = []
        if not exists:
            flags.append("✗文件缺失")
        if exists and not all(seeds):
            flags.append(f"⚠种子缺失({sum(seeds)}/2)")
        if cv_ok is False:
            flags.append(f"✗契约{cv}≠{CUR_CV}")
        elif cv_ok is None:
            flags.append("⚠无契约版本")
        if dv_ok is False:
            flags.append(f"✗dv={dv}")

        print(f"  {ver:<32} train_end={r['train_end_date']}  "
              f"种子{sum(seeds)}/2  {' '.join(flags) or '✓'}")
        if not exists:
            problems.append(f"{ver}: 文件缺失 {p}")
        if cv_ok is False:
            problems.append(f"{ver}: 契约版本不匹配")
        # 模拟自动集成过滤
        ok = (not ver.endswith("_eval")
              and cv_ok is not False and dv_ok is not False)
        if ok:
            kept.append(ver)

    print(f"\n=== 模拟自动集成过滤（当前配置下会被选中的成员）===")
    k_auto = int((cfg.get("ml") or {}).get("ensemble_k", 3)
                 or (cfg.get("ml") or {}).get("auto_ensemble_k", 3) or 3)
    picked = kept[:k_auto]
    print(f"  可用成员 {len(kept)} 个，集成取前 {k_auto} 个 → {picked}")
    if len(kept) < 2:
        # 2026-10-27：单成员是**可接受**的过渡状态（训练确定性导致多版本无多样性），
        # 只告警不判失败；用 --require-ensemble 才当失败。
        print("  ⚠ 成员不足 2 个 → 自动集成会退回单模型（过渡状态，可接受）")
        if getattr(a, "require_ensemble", False):
            problems.append("集成成员不足 2 个")
    elif len(kept) < k_auto:
        print(f"  ⚠ 成员不足 {k_auto} 个 → 集成规模缩水（仍可用）")

    if a.expect:
        if len(rows) != a.expect:
            problems.append(f"active 模型数 {len(rows)} ≠ 期望 {a.expect}")
        else:
            print(f"\n  ✓ active 模型数 = {a.expect}")

    print("\n" + "=" * 60)
    if problems:
        print(f"发现 {len(problems)} 个问题：")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("✓ 部署验证通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
