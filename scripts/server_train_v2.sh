#!/usr/bin/env bash
# v2 数据 → 特征 → 两轨训练（**在服务器上跑**）
#
# 分工（见 docs/FETCH_POLICY.md 第 7 条）：
#   抓取 = 网络受限（本地单并发慢慢来）
#   特征重算 + 训练 = CPU/内存受限（服务器 64 核 / 251GB）
#
# 用法（在服务器上执行）：
#   bash scripts/server_train_v2.sh
set -euo pipefail

export AIQ_CONFIG=/home/xianghaoyu/config_server.yaml
export PYTHONPATH=/home/xianghaoyu/ai-quant
export PYTHONIOENCODING=utf-8
export AIQ_DATA_VERSION=v2          # ← 切换数据版本（优先级高于配置文件）
cd /home/xianghaoyu/ai-quant

echo "=== [1/4] 环境确认 ==="
python3 -c "import pandas, lightgbm, baostock; print('pandas', pandas.__version__,
 'lightgbm', lightgbm.__version__)"
echo "AIQ_DATA_VERSION=$AIQ_DATA_VERSION"
python3 - <<'PY'
import os
os.environ.setdefault("AIQ_CONFIG", "/home/xianghaoyu/config_server.yaml")
from aiq.config import load_config
from aiq.ml import registry
cfg = load_config()
print("data_dir =", cfg["paths"]["data_dir"])
print("current_data_version =", registry.current_data_version())
PY

echo "=== [2/4] v2 校验 ==="
python3 scripts/validate_v2.py --dv v2

echo "=== [3/4] 训练 科创板 ==="
python3 -m aiq.cli train --profile star

echo "=== [4/4] 训练 普通A股 ==="
python3 -m aiq.cli train --profile main

echo "=== 完成，注册表最新两轨模型 ==="
python3 - <<'PY'
import os
os.environ.setdefault("AIQ_CONFIG", "/home/xianghaoyu/config_server.yaml")
from aiq.data.sqlite_store import SqliteStore
from aiq.config import load_config
from pathlib import Path
cfg = load_config()
s = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
for r in s.query("SELECT profile, model_version, status, trained_at FROM model_registry "
                 "WHERE kind='lgb' AND profile IS NOT NULL AND regime IS NULL "
                 "AND (status IS NULL OR status!='retired') "
                 "ORDER BY profile, trained_at DESC"):
    print(f"  {r['profile']:5s} {r['model_version']:32s} {r['trained_at'][:19]}")
PY
