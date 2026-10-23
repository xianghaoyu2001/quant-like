#!/usr/bin/env bash
# 服务器单任务启动器（detached）。
# 用法: server_run.sh <track> <name> <threads> [--set k=v ...]
# 输出: ~/aiq-run/<track>__<name>.log + ~/aiq-run/results/<track>__<name>.json
set -euo pipefail

TRACK="$1"; NAME="$2"; THREADS="${3:-8}"; shift 3 || true
ROOT="$HOME/ai-quant"
OUT="$HOME/aiq-run"
mkdir -p "$OUT/results" "$HOME/aiq-data/cache"
LOG="$OUT/${TRACK}__${NAME}.log"

cd "$ROOT"
# setsid + nohup：断连不杀；-u 让日志实时落盘
nohup setsid env \
    AIQ_CONFIG="$HOME/config_server.yaml" \
    PYTHONPATH="$ROOT" \
    AIQ_THREADS="$THREADS" \
    OMP_NUM_THREADS="$THREADS" \
    AIQ_TASK_LOCK_SUFFIX="${TRACK}_${NAME}" \
    python3 -u scripts/server_grid.py \
        --track "$TRACK" --name "$NAME" \
        --out-dir "$OUT/results" "$@" \
    > "$LOG" 2>&1 &
PID=$!
echo "$PID" > "$OUT/${TRACK}__${NAME}.pid"
echo "launched $TRACK/$NAME pid=$PID threads=$THREADS log=$LOG"
