#!/usr/bin/env bash
# 服务器自动驾驶：等缓存落盘 → 清理旧代码的无效结果 → 投放实验矩阵。
#
# 为什么要"清旧结果"：第一个 baseline 任务是用**旧代码**跑的（那时还没有
# ic_test_series）。它的结果 JSON 缺逐日 IC 序列 → server_report 无法做配对检验，
# 而批量脚本看到 JSON 存在又会永久跳过。所以必须删掉重跑。
#
# 用法（nohup 挂后台，脱离终端）：
#   CONC=6 nohup bash scripts/server_autopilot.sh > ~/aiq-run/autopilot.log 2>&1 &
set -uo pipefail
ROOT="$HOME/ai-quant"
OUT="$HOME/aiq-run"
CONC="${CONC:-6}"
ONLY="${ONLY:-all}"

cd "$ROOT"
echo "[autopilot] $(date '+%F %T') 开始等待特征缓存"
bash scripts/server_wait_cache.sh 14400 1 || { echo "[autopilot] 缓存超时，退出"; exit 1; }
echo "[autopilot] $(date '+%F %T') 缓存就绪，清理无序列的旧结果"
for f in "$OUT"/results/*.json; do
    [ -e "$f" ] || continue
    if ! grep -q ic_test_series "$f" 2>/dev/null; then
        rm -f "$f"
        echo "  removed stale (no ic_test_series): $(basename "$f")"
    fi
done
echo "[autopilot] $(date '+%F %T') 投放矩阵 conc=$CONC only=$ONLY"
bash scripts/server_grid_batch.sh "$CONC" "$ONLY"
echo "[autopilot] $(date '+%F %T') 投放完成"
ls -1 "$OUT"/results/ 2>/dev/null | sed 's/^/  /'
