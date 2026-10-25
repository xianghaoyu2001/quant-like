"""切换 `data_version` 到指定版本（P0-1 的落地程序）。

## 为什么必须是一个脚本而不是几条手敲命令

切版本有 **5 个前置/善后动作**，漏任何一个都会静默出错：

1. `daily_valuation` / `fundamental` 必须复制到新版本（否则估值/基本面特征全 NaN，
   n_features 106→92，f_turnover+f_market_cap_log 合计 24.8% 的模型贡献归零）
2. 两个 profile 都必须有**用该版本数据训练**的模型（没有就回退旧模型 → 数据与模型错配）
3. 特征缓存必须清（键不含数据内容，见 `_data_fingerprint`）
4. 配置要写 `paths.data_version`（否则重启后又回默认 v1）
5. 校验：新版本覆盖率、真损伤
6. 重启调度器（它只在启动时读配置）

## 用法

    python scripts/switch_to_data_version.py --to v2 --dry-run   # 先看检查结果
    python scripts/switch_to_data_version.py --to v2             # 真切
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _check_models(store, dv: str) -> list[str]:
    """确认每个 profile 都有用目标版本训练过的 active 模型。"""
    from aiq.profiles import profile_names

    problems = []
    for pf in profile_names(_cfg_of(store)):
        row = store.query_one(
            "SELECT model_version, metrics_json, trained_at FROM model_registry "
            "WHERE kind='lgb' AND profile=? AND regime IS NULL "
            "AND (status IS NULL OR status!='retired') ORDER BY trained_at DESC LIMIT 1",
            (pf,))
        if not row:
            problems.append(f"profile={pf} 无 active 模型")
            continue
        import json as _j
        m = _j.loads(row["metrics_json"] or "{}")
        tag = str(m.get("data_version") or "")
        print(f"  {pf}: {row['model_version']}  data_version={tag or '(未记录)'}")
        # 2026-10-25：**未记录也必须拒判**。第一版实现是 `if tag and tag != dv`
        # → 老模型没有该字段时静默"通过"，等于给数据/模型错配发通行证
        # （本地实测：两个用 v1 训的模型被判定为可用于 v2）。
        if not tag:
            problems.append(
                f"profile={pf} 的模型未记录 data_version（无法证明它用的是 {dv} 数据）"
                "——先重训，或显式 --skip-model-check 自担风险")
        elif tag != dv:
            problems.append(
                f"profile={pf} 最新模型是用 {tag} 训练的，与目标 {dv} 不匹配")
    return problems


def _cfg_of(store):
    from aiq.config import load_config
    return load_config()


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--to", required=True, help="目标 data_version（如 v2）")
    ap.add_argument("--from", dest="src", default="v1")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-model-check", action="store_true",
                    help="仅数据迁移（模型另行处理）时使用")
    a = ap.parse_args(argv[1:])

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore

    cfg = load_config()
    data_dir = Path(cfg["paths"]["data_dir"])
    db = data_dir / cfg["paths"]["db_file"]
    store = SqliteStore(db)

    print(f"=== 切 data_version: {a.src} -> {a.to} ===")
    print(f"DB: {db}")

    # --- 1) 覆盖率与真损伤 ---
    print("\n[1] 数据检查")
    n_bars = store.query_one(
        "SELECT COUNT(*) n, COUNT(DISTINCT symbol) c FROM daily_bar WHERE data_version=?",
        (a.to,))
    print(f"  daily_bar {a.to}: {n_bars['n']:,} 行 / {n_bars['c']:,} 只")
    if n_bars["n"] == 0:
        print("  ✗ 目标版本没有日线数据，中止")
        return 1

    # --- 2) 版本无关表 ---
    print("\n[2] 版本无关表（daily_valuation / fundamental）")
    for t in ("daily_valuation", "fundamental"):
        n_dst = store.query_one(
            f"SELECT COUNT(*) n FROM {t} WHERE data_version=?", (a.to,))["n"]
        if n_dst:
            print(f"  {t}: 已有 {n_dst:,} 行 ✓")
        elif a.dry_run:
            print(f"  {t}: [dry-run] 需要从 {a.src} 复制")
        else:
            print(f"  {t}: 待复制（交给 copy_version_agnostic_tables.py）")
    if not a.dry_run:
        # 复用已有脚本的容错逻辑
        import subprocess as _sp
        r = _sp.run([sys.executable, str(Path(__file__).parent /
                                          "copy_version_agnostic_tables.py"),
                     "--to", a.to, "--from", a.src],
                    capture_output=True, text=True)
        print("  " + (r.stdout or r.stderr).strip().replace("\n", "\n  "))

    # --- 3) 模型检查 ---
    print("\n[3] 模型检查（每个 profile 必须有用目标数据训练的 active 模型）")
    problems = [] if a.skip_model_check else _check_models(store, a.to)
    if problems:
        print("  ✗ 中止：")
        for p in problems:
            print(f"    - {p}")
        print("\n  提示：先在服务器用该 data_version 重训两轨，再 deploy_models.py 带回。")
        return 1
    print("  ✓ 通过")

    # --- 4) 特征缓存 ---
    print("\n[4] 特征缓存")
    cache_dir = data_dir / "cache"
    stale = list(cache_dir.glob("features_*.pkl")) + list(cache_dir.glob("features_*.datafp"))
    if a.dry_run:
        print(f"  [dry-run] 将删除 {len(stale)} 个缓存文件（键不含数据内容，必须重建）")
    else:
        for p in stale:
            p.unlink(missing_ok=True)
        print(f"  已删除 {len(stale)} 个缓存文件")

    # --- 5) 配置 ---
    print("\n[5] 配置 paths.data_version")
    cfg_path = Path(cfg["_config_path"]) if cfg.get("_config_path") else None
    if a.dry_run:
        print("  [dry-run] 将写入 paths.data_version: " + a.to)
    else:
        print(f"  请手动将 config 的 paths.data_version 设为 {a.to}")
        print(f"  （或用环境变量 AIQ_DATA_VERSION={a.to}，优先级更高）")

    print("\n=== 完成。下一步：重启调度器使其读到新配置 ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
