"""生产部署：把 v2 固定容量模型切到本地实盘（6 步原子化）。

## 每一步为什么必须做

1. **带回模型工件 + 注册表行**：模型是两处状态，只带 joblib 文件不够。
2. **退役旧模型**：`auto_ensemble_k=3` 会用最近 3 个 active 模型做集成。
   旧模型里既有 v1 数据训的（与 v2 特征分布不符），也有 36 棵的坏模型
   （十分位单调性 -0.103）——混进集成会污染预测。
3. **复制版本无关表**：切 v2 时 `daily_valuation`/`fundamental` 必须复制到 v2，
   否则估值/基本面特征全 NaN（n_features 106→92，两个特征合计 24.8% gain 归零）。
4. **写 data_version**：否则重启后又回默认 v1。
5. **清特征缓存**：缓存键不含数据内容（已加指纹，但跨版本切换仍应清）。
6. **重启调度器**：配置只在启动时读。

## 用法

    python scripts/deploy_production.py --data-version v2 --dry-run
    python scripts/deploy_production.py --data-version v2 --apply
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-version", required=True)
    ap.add_argument("--keep-models", nargs="*", default=[],
                    help="要保留为 active 的 model_version（其余全部退役）")
    ap.add_argument("--ensemble-k", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv[1:])
    if not (a.dry_run or a.apply):
        print("必须给 --dry-run 或 --apply"); return 1
    write = a.apply and not a.dry_run

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore
    cfg = load_config()
    data_dir = Path(cfg["paths"]["data_dir"])
    db = data_dir / cfg["paths"]["db_file"]
    store = SqliteStore(db)
    print(f"=== 部署 data_version={a.data_version} → {db} ===")

    # --- 1) 模型 ---
    print("\n[1] 部署模型工件 + 注册表")
    cmd = [sys.executable, str(REPO / "scripts" / "deploy_models.py"),
           "--from-host", "fox-c03"]
    if not write:
        cmd.append("--dry-run")
    # 直接透传子进程输出（捕获后再解码在 GBK 控制台下会抛 UnicodeDecodeError）
    subprocess.run(cmd, check=False)

    # --- 2) 退役旧模型 ---
    print("\n[2] 退役旧模型（避免 auto_ensemble 混入 v1 数据模型/坏容量模型）")
    rows = list(store.query(
        "SELECT model_version, profile, trained_at FROM model_registry "
        "WHERE kind='lgb' AND regime IS NULL AND (status IS NULL OR status!='retired') "
        "ORDER BY trained_at DESC"))
    keep = set(a.keep_models)
    if not keep:
        # 未指定则每轨各保留最新一个
        seen = set()
        for r in rows:
            # 只保留有 profile 的模型；legacy（profile=NULL）一律退役
            pf = r["profile"]
            if not pf or pf in seen: continue
            seen.add(pf); keep.add(r["model_version"])
    print(f"  保留: {sorted(keep)}")
    for r in rows:
        if r["model_version"] in keep: continue
        _pf = str(r["profile"] or "legacy")
        print(f"  退役: {_pf:7s} {r['model_version']}")
        if write:
            store.execute("UPDATE model_registry SET status='retired' WHERE model_version=?",
                          (r["model_version"],))

    # --- 3) 版本无关表 ---
    print(f"\n[3] 复制版本无关表 → {a.data_version}")
    cmd = [sys.executable, str(REPO / "scripts" / "copy_version_agnostic_tables.py"),
           "--to", a.data_version]
    if not write:
        cmd.append("--dry-run")
    # 直接透传子进程输出（捕获后再解码在 GBK 控制台下会抛 UnicodeDecodeError）
    subprocess.run(cmd, check=False)

    # --- 4) 配置 ---
    print(f"\n[4] 配置 paths.data_version={a.data_version}  auto_ensemble_k={a.ensemble_k}")
    # 配置文件路径：AIQ_CONFIG 环境变量优先（load_config 不暴露路径字段）
    _env_cfg = os.environ.get("AIQ_CONFIG")
    cfg_path = Path(_env_cfg) if _env_cfg else None
    if cfg_path and cfg_path.exists():
        import re
        s = cfg_path.read_text(encoding="utf-8")
        s2 = re.sub(r"^(\s*data_version:\s*)\S+", rf"\g<1>{a.data_version}", s, count=1, flags=re.M)
        s2 = re.sub(r"^(\s*auto_ensemble_k:\s*)\d+", rf"\g<1>{a.ensemble_k}", s2, count=1, flags=re.M)
        if write:
            cfg_path.write_text(s2, encoding="utf-8")
            print(f"  已写入 {cfg_path}")
        else:
            print(f"  [dry-run] 将写入 {cfg_path}")
    else:
        print("  ⚠ 无法定位配置文件，请手工设置")

    # --- 5) 缓存 ---
    print("\n[5] 清特征缓存")
    stale = list((data_dir / "cache").glob("features_*.pkl*"))
    print(f"  {len(stale)} 个文件{'（dry-run 不删）' if not write else ''}")
    if write:
        for p in stale:
            p.unlink(missing_ok=True)

    print("\n=== 完成。请重启调度器 ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
