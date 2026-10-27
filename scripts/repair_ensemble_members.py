#!/usr/bin/env python
"""修复生产注册表：让 ml.auto_ensemble_k 的时序集成重新凑齐成员。

## 背景（2026-10-27 审计 B6，生产实证）

生产日志从 2026-10-27 02:44 起持续输出：

    WARNING 自动时序集成成员不足（regime=全量 需要≥2 实得 1：['lgb_20261026_224449_main']）
    → 退回单模型

原因：`scripts/deploy_models.py --retire-others` 把该轨其余模型**全部**退役，
而运行时 `ml.auto_ensemble_k=3` 需要最近 3 个同轨非退役模型做 rank 平均。
文档记录过集成 alpha +0.0179（t=2.05）> 任何单成员，所以这不是装饰性配置。

根因已在 deploy_models.py 修掉（只退役超出集成窗口的模型）。本脚本负责把**已经被
退役掉**的历史成员按口径校验后恢复，让集成立刻生效。

## 口径校验（任一不满足就不恢复）

- 不是评估产物（版本名不以 `_eval` 结尾）
- metrics.data_version == 当前 data version
- metrics.label_h == cfg.ml.label_h（缺失视为旧模型，跳过）
- metrics.label_mode 为 forward（或缺失）
- metrics.label_transform 为 raw（或缺失）
- metrics.feature_contract_version == 当前 FEATURE_CONTRACT_VERSION（缺失跳过——旧契约
  的模型在新特征公式下不可用）

## 用法

    # 只看计划（默认，不写库）
    python scripts/repair_ensemble_members.py --db E:/aiq-portable/data/aiq.db
    # 真正写库
    python scripts/repair_ensemble_members.py --db E:/aiq-portable/data/aiq.db --apply
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path


def _load_cfg():
    try:
        from aiq.config import load_config
        return load_config()
    except Exception:  # noqa: BLE001
        return {}


def _compat(metrics: dict, cfg: dict) -> tuple[bool, str]:
    """口径校验：返回 (ok, reason)。"""
    try:
        from aiq.features.pipeline import FEATURE_CONTRACT_VERSION as _fcv
    except Exception:  # noqa: BLE001
        _fcv = None
    ml = (cfg or {}).get("ml") or {}
    dv = None
    try:
        from aiq.ml import registry as _reg
        dv = _reg.current_data_version()
    except Exception:  # noqa: BLE001
        dv = None
    want_h = ml.get("label_h")
    if metrics.get("data_version") and dv and metrics["data_version"] != dv:
        return False, f"data_version {metrics['data_version']}≠{dv}"
    if want_h is not None and metrics.get("label_h") is not None:
        if int(metrics["label_h"]) != int(want_h):
            return False, f"label_h {metrics['label_h']}≠{want_h}"
    if metrics.get("label_mode") not in (None, "forward"):
        return False, f"label_mode {metrics['label_mode']}"
    if metrics.get("label_transform") not in (None, "raw"):
        return False, f"label_transform {metrics['label_transform']}"
    mcv = metrics.get("feature_contract_version")
    if _fcv is not None:
        if not mcv:
            return False, "缺 feature_contract_version（旧契约）"
        if str(mcv) != str(_fcv):
            return False, f"契约 {mcv}≠{_fcv}"
    return True, ""


def main(argv: list[str]) -> int:
    # Windows 控制台默认 GBK，日志里的 ✓/✗ 会 UnicodeEncodeError（实测崩在最后一行）。
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=r"E:/aiq-portable/data/aiq.db")
    ap.add_argument("--profile", default="main")
    ap.add_argument("--k", type=int, default=0, help="目标 active 成员数（0=取配置 auto_ensemble_k）")
    ap.add_argument("--apply", action="store_true", help="真正写库（默认只看计划）")
    a = ap.parse_args(argv[1:])

    db = Path(a.db)
    if not db.exists():
        print(f"✗ 数据库不存在: {db}")
        return 2
    cfg = _load_cfg()
    k = int(a.k or ((cfg.get("ml") or {}).get("auto_ensemble_k", 3) or 3))
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro" if not a.apply else str(db), uri=not a.apply)
    con.row_factory = sqlite3.Row
    rows = list(con.execute(
        "SELECT model_version, status, regime, profile, trained_at, metrics_json "
        "FROM model_registry WHERE kind='lgb' AND profile=? AND regime IS NULL "
        "ORDER BY trained_at DESC", (a.profile,)))
    if not rows:
        print(f"✗ 该轨没有模型: profile={a.profile}")
        return 2
    active = [r for r in rows if (r["status"] or "active") != "retired"]
    print(f"轨={a.profile}  目标成员数 k={k}  当前 active={len(active)}")
    if len(active) >= k:
        print("✓ 已有足够成员，无需修复。")
        return 0
    need = k - len(active)
    plan: list[str] = []
    for r in rows:
        if (r["status"] or "") != "retired":
            continue
        if str(r["model_version"]).endswith("_eval"):
            continue
        try:
            m = json.loads(r["metrics_json"] or "{}")
        except Exception:  # noqa: BLE001
            continue
        ok, why = _compat(m, cfg)
        if not ok:
            print(f"  跳过 {r['model_version']}: {why}")
            continue
        plan.append(r["model_version"])
        if len(plan) >= need:
            break
    if not plan:
        print("✗ 没有口径兼容的历史成员可恢复 → 需要重训（本次修复的 deploy_refit_all 生效后即可）")
        return 1
    print("计划恢复（按 trained_at 从新到旧）:")
    for v in plan:
        print(f"  + {v}")
    if not a.apply:
        print("\n[dry-run] 未写库。确认无误后加 --apply。")
        return 0
    for v in plan:
        con.execute("UPDATE model_registry SET status='active' WHERE model_version=?", (v,))
    con.commit()
    print(f"\n✓ 已恢复 {len(plan)} 个成员，active 数 {len(active) + len(plan)}/{k}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
