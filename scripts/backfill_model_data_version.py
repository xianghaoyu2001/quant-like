"""为已注册模型回填 `metrics_json.data_version`（按**已知出处**，不是猜测）。

## 为什么需要

`train.py` 从 2026-10-25 22:20 起才在 metrics 里记录 `data_version`。此前注册的
模型（包括 22:05 那次 v2 重训的 main 模型）没有该字段 → `switch_to_data_version.py`
的模型检查会拒判（这是**正确的保守行为**，见该脚本第一个版本的假通过教训）。

## 为什么可以安全回填

回填**不是猜测**：训练链由明确的命令启动，环境变量 `AIQ_DATA_VERSION=v2` 与
日志时间戳可交叉核对。脚本要求显式给出 `--model-version` 清单 + `--reason`，
并把出处写入 metrics 的 `data_version_provenance` 字段，事后可审计。

## 用法

    python scripts/backfill_model_data_version.py \
        --db /home/xianghaoyu/aiq-data/aiq.db \
        --model-version lgb_20261025_210458_main \
        --data-version v2 \
        --reason "2026-10-25 v2 重训链（AIQ_DATA_VERSION=v2, 日志 train_main_v2d.log 22:05 注册）" \
        --apply
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--model-version", action="append", required=True)
    ap.add_argument("--data-version", required=True)
    ap.add_argument("--reason", required=True)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv[1:])

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from aiq.data.sqlite_store import SqliteStore

    store = SqliteStore(Path(a.db))
    n_ok = 0
    for mv in a.model_version:
        row = store.query_one(
            "SELECT metrics_json FROM model_registry WHERE model_version=?", (mv,))
        if not row:
            print(f"  ✗ {mv}: 注册表里没有")
            continue
        m = json.loads(row["metrics_json"] or "{}")
        cur = m.get("data_version")
        if cur == a.data_version:
            print(f"  - {mv}: 已是 {cur}，跳过")
            continue
        if cur and cur != a.data_version:
            print(f"  ✗ {mv}: 已记录为 {cur}，与要回填的 {a.data_version} 冲突，拒绝")
            continue
        m["data_version"] = a.data_version
        m["data_version_provenance"] = a.reason
        if not a.apply:
            print(f"  [dry-run] {mv}: 将回填 data_version={a.data_version}")
            n_ok += 1
            continue
        store.execute("UPDATE model_registry SET metrics_json=? WHERE model_version=?",
                      (json.dumps(m, ensure_ascii=False), mv))
        print(f"  ✓ {mv}: 已回填 data_version={a.data_version}")
        n_ok += 1
    verdict = "待应用" if not a.apply else "已应用"
    print(f"\n{verdict} {n_ok} 个模型")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
