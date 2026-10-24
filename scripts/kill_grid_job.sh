#!/bin/bash
# 按**进程组**终止实验任务（含 fork 出的特征 worker 子进程）。
#
# ## 为什么需要它（2026-10-24 实测事故）
#
# `server_run.sh` 用 `nohup setsid` 启动任务，任务会 fork 出 16 个特征 worker
# （`compute_features_cached` 的进程池）。这些 worker **命令行与父进程完全相同**，
# 且不随父进程退出而结束。
#
# 直接 `kill <父pid>` 只杀父进程 → worker 变成孤儿继续空转。实测积累到
# **16 个孤儿、空转 10 小时、各占 2.4% CPU + 大量内存**（清理后内存 129G→17G）。
#
# 正确做法：杀**整个进程组**。`setsid` 让任务成为会话首进程，其 PGID == 父 PID，
# 因此 `kill -TERM -<pid>` 会连同所有子进程一起终止。
#
# 用法：
#   bash scripts/kill_grid_job.sh star mh        # 按 <track>__<name>.pid
#   bash scripts/kill_grid_job.sh --all          # 终止全部实验任务
set -u

RUN_DIR="${AIQ_RUN_DIR:-$HOME/aiq-run}"

kill_group() {
    local pid="$1" label="$2"
    [ -z "$pid" ] && return
    kill -0 "$pid" 2>/dev/null || { echo "  $label: pid $pid 已退出"; return; }
    local pgid
    pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
    if [ -n "$pgid" ]; then
        echo "  $label: kill 进程组 -$pgid（含 worker）"
        kill -TERM "-$pgid" 2>/dev/null
        sleep 3
        kill -KILL "-$pgid" 2>/dev/null
    else
        echo "  $label: 取不到 pgid，退化为杀单进程"
        kill -TERM "$pid" 2>/dev/null
        sleep 2
        kill -KILL "$pid" 2>/dev/null
    fi
    rm -f "$RUN_DIR/$label.pid"
}

if [ "${1:-}" = "--all" ]; then
    for f in "$RUN_DIR"/*.pid; do
        [ -e "$f" ] || continue
        kill_group "$(cat "$f" 2>/dev/null)" "$(basename "$f" .pid)"
    done
    exit 0
fi

if [ $# -lt 2 ]; then
    echo "用法: $0 <track> <name> | $0 --all"
    exit 2
fi
kill_group "$(cat "$RUN_DIR/$1__$2.pid" 2>/dev/null)" "$1__$2"
