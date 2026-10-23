#!/usr/bin/env bash
# 判定缓存是否已落盘（第一个训练任务会把缓存写出来）。
# 用法: server_wait_cache.sh <超时秒> [最少文件数]
set -uo pipefail
TIMEOUT="${1:-7200}"
MIN="${2:-1}"
CACHE="$HOME/aiq-data/cache"
T0=$(date +%s)
while true; do
    N=$(find "$CACHE" -maxdepth 1 -name 'features_*.pkl' 2>/dev/null | wc -l)
    if [ "$N" -ge "$MIN" ]; then
        echo "cache_ready n=$N"
        find "$CACHE" -maxdepth 1 -name 'features_*.pkl' -printf '%f %s bytes %TY-%Tm-%Td %TH:%TM\n'
        exit 0
    fi
    NOW=$(date +%s)
    if [ $((NOW - T0)) -ge "$TIMEOUT" ]; then
        echo "cache_timeout after ${TIMEOUT}s n=$N"
        exit 1
    fi
    sleep 30
done
