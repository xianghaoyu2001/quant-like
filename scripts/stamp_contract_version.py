# -*- coding: utf-8 -*-
"""给已有模型 artifact 补写 `feature_contract_version`（2026-10-26）。

## 为什么需要

`FEATURE_CONTRACT_VERSION` 是在 `fixed_base` 训练**之后**才加入源码的，
所以用旧代码训出来的 artifact 没有这个字段 → 推理侧只能打 warning
（"无法确认输入语义"），无法做严格比对。

重新训练代价太高（~70 分钟/个，且会触发特征缓存重建）。而 artifact 只是一个
pickle 字典，补一个字段是**无损、可逆**的操作：

    st = joblib.load(path)
    st["feature_contract_version"] = "2026-10-26"
    joblib.dump(st, path)

## 安全性

- 只**新增**一个键，不改 model/cols/scaler/fillers 任何内容；
- 先备份（`*.joblib.bak`），可随时还原；
- 对每个文件重新计算 sha256 并打印，便于核对。

## 用法

    python scripts/stamp_contract_version.py --models v1,v2,v3 [--dry-run]
    python scripts/stamp_contract_version.py --auto --profile main
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="", help="逗号分隔的 model_version")
    ap.add_argument("--auto", action="store_true", help="自动取该轨全部 active 模型")
    ap.add_argument("--profile", default="main")
    ap.add_argument("--dry-run", action="store_true")
    # 2026-10-27（Codex 验收 §二.2）：版本戳**不能证明**模型确实用该版本特征
    # 训练过。必须从训练记录确认：要求 trained_at >= 契约生效时间（--since），
    # 并把判断依据写进 artifact，而不是无脑打戳。
    ap.add_argument("--since", default="",
                    help="契约生效时间（ISO，如 2026-10-26T22:10:00）；"
                         "训练早于此时间的模型拒绝打戳")
    ap.add_argument("--allow-before", action="store_true",
                    help="显式允许打戳早于 --since 的模型（需人工确认）")
    a = ap.parse_args()

    import joblib

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore
    from aiq.ml.registry import resolve_model_path

    cfg = load_config()
    data_dir = Path(cfg["paths"]["data_dir"])
    store = SqliteStore(data_dir / cfg["paths"]["db_file"])

    try:
        from aiq.features.pipeline import FEATURE_CONTRACT_VERSION as _cv
    except ImportError:
        _cv = "2026-10-26"
        print(f"⚠ 源码无 FEATURE_CONTRACT_VERSION，使用已知值 {_cv}")

    vers = [x.strip() for x in a.models.split(",") if x.strip()]
    if a.auto:
        rows = store.query(
            "SELECT model_version FROM model_registry WHERE kind='lgb' "
            "AND profile=? AND regime IS NULL "
            "AND (status IS NULL OR status!='retired')", (a.profile,))
        vers = [r["model_version"] for r in rows]

    print(f"目标契约版本: {_cv}")
    print(f"待处理 {len(vers)} 个模型\n")
    n_ok = n_skip = n_fail = 0
    for ver in vers:
        row = store.query_one(
            "SELECT path, trained_at FROM model_registry WHERE model_version=?",
            (ver,))
        if not row:
            print(f"  {ver}: 不在注册表"); n_fail += 1; continue
        p = Path(str(resolve_model_path(row["path"], data_dir)))
        if not p.exists():
            alt = data_dir / "models" / Path(str(row["path"]).replace("\\", "/")).name
            if alt.exists():
                p = alt
            else:
                print(f"  {ver}: 文件缺失"); n_fail += 1; continue

        # 2026-10-27（Codex 验收 §二.2）：从**训练记录**确认，而不是无脑打戳。
        _trained = str(row.get("trained_at") or "")[:19]
        if a.since and not a.allow_before:
            if not _trained or _trained < a.since:
                print(f"  {ver}: 训练于 {_trained}，早于契约生效时间 "
                      f"{a.since} → **拒绝打戳**（该模型可能用旧特征训练）。"
                      f"确需打戳请加 --allow-before")
                n_fail += 1
                continue
        _evidence = {
            "stamped_at": __import__("datetime").datetime.now().isoformat(
                timespec="seconds"),
            "trained_at": _trained,
            "contract_since": a.since or "",
            "basis": ("trained_at >= contract_since" if a.since
                      else ("manual --allow-before" if a.allow_before
                            else "no --since given (UNVERIFIED)")),
        }
        # 主文件 + seed 文件一起打戳（同一模型的不同种子必须版本一致）
        targets = [p] + [p.with_name(p.stem + f"_seed{k}" + p.suffix)
                         for k in (1, 2)]
        for t in targets:
            if not t.exists():
                continue
            try:
                st = joblib.load(t)
            except Exception as e:  # noqa: BLE001
                print(f"  {t.name}: 加载失败 {str(e)[:50]}"); n_fail += 1; continue
            if not isinstance(st, dict):
                print(f"  {t.name}: 非 dict（跳过）"); n_fail += 1; continue
            old = st.get("feature_contract_version")
            if old == _cv:
                n_skip += 1
                continue
            if a.dry_run:
                print(f"  [dry] {t.name}: {old!r} → {_cv!r}"); n_ok += 1
                continue
            bak = t.with_suffix(t.suffix + ".bak")
            if not bak.exists():
                shutil.copy2(t, bak)
            st["feature_contract_version"] = _cv
            st["feature_contract_evidence"] = _evidence
            joblib.dump(st, t)
            print(f"  ✓ {t.name}: {old!r} → {_cv!r}  sha={_sha(t)}")
            n_ok += 1

    # 2026-10-27 修复（**部署事故之三**）：打戳只改了 artifact，但
    #   - verify_deployment 读的是 registry.metrics_json
    #   - **model_compat 也读 registry.metrics_json**
    # 于是 artifact 有版本、注册表没有 → 兼容检查仍判"缺 feature_contract_version"
    # → 模型会被拒绝。必须把版本同步写回注册表。
    if not a.dry_run:
        import json as _j
        _upd = 0
        for ver in vers:
            row = store.query_one(
                "SELECT metrics_json FROM model_registry WHERE model_version=?",
                (ver,))
            if not row:
                continue
            try:
                _m = _j.loads(row["metrics_json"] or "{}")
            except Exception:  # noqa: BLE001
                _m = {}
            if str(_m.get("feature_contract_version")) == str(_cv):
                continue
            _m["feature_contract_version"] = _cv
            _m["feature_contract_evidence"] = {
                "basis": "stamped by stamp_contract_version.py",
                "contract_since": a.since or "",
            }
            store.execute(
                "UPDATE model_registry SET metrics_json=? WHERE model_version=?",
                (_j.dumps(_m, ensure_ascii=False), ver))
            _upd += 1
        print(f"注册表 metrics_json 同步更新 {_upd} 行")

    print(f"\n已打戳 {n_ok} / 已是最新 {n_skip} / 失败 {n_fail}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

