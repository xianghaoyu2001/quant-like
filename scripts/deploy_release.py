# -*- coding: utf-8 -*-
"""一键部署一个"模型版本组"到本地生产（2026-10-26）。

## 为什么需要脚本

生产部署是**四处状态**同时变更，任何一处漏掉都会静默降级：

  1. `data/models/*.joblib` + `_seed1/_seed2`（工件）
  2. `model_registry`（元数据 + 用途 + 契约版本）
  3. 旧模型**退役**（否则时序集成仍会把旧契约模型选进来）
  4. 调度器**重启**（进程内有模型/配置缓存）

本脚本按顺序执行，每一步失败即中止（fail-closed），并在最后跑
`verify_deployment.py` 复核。

## 步骤

  1. 拉取指定版本组的工件（含种子）
  2. 给 artifact 补 `feature_contract_version`（无损，带 .bak 备份）
  3. 写注册表
  4. 退役该轨其余模型
  5. 验证：模型数 / 种子齐 / 契约版本 / 模拟集成成员
  6. 提示重启调度器（step 6 需要人工，因为要停进程）

## 用法

    python scripts/deploy_release.py --versions v1,v2,v3
    python scripts/deploy_release.py --versions v1,v2,v3 --dry-run
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def run(cmd: list[str], desc: str) -> int:
    print(f"\n{'=' * 66}\n▶ {desc}\n{'=' * 66}")
    r = subprocess.run(cmd, cwd=str(ROOT))
    if r.returncode != 0:
        print(f"✗ 失败（退出码 {r.returncode}）—— 已中止")
    else:
        print(f"✓ {desc} 完成")
    return r.returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", required=True,
                    help="逗号分隔的 model_version 组（将替换该轨全部模型）")
    ap.add_argument("--profile", default="main")
    ap.add_argument("--host", default="fox-c03")
    ap.add_argument("--dry-run", action="store_true")
    # 2026-10-27（Codex 验收 §二.2）：契约版本必须从训练记录确认，
    # 传入特征契约生效时间；训练早于它的模型会被拒绝打戳。
    ap.add_argument("--contract-since", default="2026-10-26T22:10:00",
                    help="特征契约生效时间（ISO）。训练早于此的模型拒绝打戳")
    a = ap.parse_args()

    vers = [x.strip() for x in a.versions.split(",") if x.strip()]
    if not vers:
        print("--versions 不能为空")
        return 1
    print(f"部署版本组（{len(vers)} 个）: {vers}")
    print(f"目标轨: {a.profile}   来源主机: {a.host}")
    if a.dry_run:
        print("\n[dry-run] 只打印将执行的命令，不落地")

    only = ",".join(vers)
    steps: list[tuple[list[str], str]] = [
        ([PY, "scripts/deploy_models.py", "--from-host", a.host,
          "--only", only], "① 拉取工件（含种子）并写注册表"),
        ([PY, "scripts/stamp_contract_version.py", "--models", only,
          "--since", a.contract_since],
         "② 补写 feature_contract_version（从训练记录确认）"),
        ([PY, "scripts/verify_deployment.py", "--expect", str(len(vers))],
         "③ 部署验证（数量/种子/契约/集成成员）"),
    ]
    # retire 需要和 deploy 一起做：deploy_models 的 --retire-others 在写表之后执行，
    # 所以把 retire 合进第①步的调用里（下面重建一次命令）。
    steps[0] = ([PY, "scripts/deploy_models.py", "--from-host", a.host,
                 "--only", only, "--retire-others"],
                "① 拉取工件（含种子）+ 写注册表 + 退役其余模型")

    for cmd, desc in steps:
        print("  $ " + " ".join(cmd))
        if a.dry_run:
            continue
        rc = run(cmd, desc)
        if rc != 0:
            return rc

    print(f"\n{'=' * 66}")
    if a.dry_run:
        print("[dry-run] 未执行任何变更")
        return 0
    print("✓ 部署完成。剩余步骤（需人工）：")
    print("  1. 重启调度器：停止 aiq.exe 后重新 run")
    print("  2. 跑一次 dry-run 周期确认 recs 正常、无契约版本 ERROR")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
