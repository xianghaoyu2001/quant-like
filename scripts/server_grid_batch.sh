#!/usr/bin/env bash
# 服务器实验矩阵批量启动器（等缓存落盘 → 限并发投入）
#
# 设计要点
# 1. **必须先有缓存**：第一个训练任务会把 features_*.pkl 写出来；在此之前并发启动
#    会让 N 个进程同时构建缓存（各自吃 10GB+，且互相覆盖），是灾难。
# 2. **限并发**：每个任务的峰值内存约 10~20GB（main 轨更大），并发数由参数控制，
#    默认 6（6×20=120GB < 251GB）。
# 3. **幂等**：已有 results/<track>__<name>.json 或 .pid 存活的任务自动跳过，
#    因此可以反复跑这个脚本把漏掉的补上。
#
# 用法:
#   bash scripts/server_grid_batch.sh [并发数] [只跑某轨 star|main]
set -uo pipefail

CONC="${1:-6}"
ONLY="${2:-all}"
ROOT="$HOME/ai-quant"
OUT="$HOME/aiq-run"

cd "$ROOT"

# ---------- 1. 等缓存 ----------
echo "[batch] 等待特征缓存落盘..."
if ! bash scripts/server_wait_cache.sh 10800 1; then
    echo "[batch] 缓存未就绪，退出（请先跑一个 base_bin 任务建缓存）"
    exit 1
fi
echo "[batch] 缓存就绪，开始投放"

# ---------- 2. 任务清单 ----------
# 每个条目: track|name|threads|额外参数
JOBS=()
add() { JOBS+=("$1|$2|$3|$4"); }

for T in star main; do
    if [ "$ONLY" != "all" ] && [ "$ONLY" != "$T" ]; then continue; fi
    # V1 生产基线：raw 目标 + 中位数二值化（现行）
    add "$T" base_bin     8 ""
    # V2 【A 方案】秩变换 + 连续回归（保留幅度、无肥尾）
    add "$T" rank_cont    8 "--set ml.label_transform=rank_pct --set ml.fit_labels=continuous"
    # V3 对照：连续回归但不做秩变换（区分"换损失"与"换目标"两个效应）
    add "$T" raw_cont     8 "--set ml.fit_labels=continuous"
    # V4 种子数 1（检验"3 seed 等权平均是否被小树成员稀释"）
    add "$T" nseed1       8 "--set ml.n_seeds=1"
    # V5 早停耐心 300→100（检验"耐心是否在选噪声"）
    add "$T" es100        8 "--set ml.lgb_params.early_stopping_rounds=100"
    # V6 三屏障标签（目标与真实退出规则对齐）
    add "$T" tb           8 "--set ml.label_mode=triple_barrier"
    # V7 市值维度修复（股本锚定重建：把 2026-10 覆盖 0% 的 f_market_cap_log 补回来）
    #    背景：该列取自东财快照 f21，东财 2026-08-07 被封 → 10 月全 NULL，模型
    #    的 size 维度实质失效。cap_log_rep 用 shares_asof×close 重建（实测 10 月
    #    覆盖 99.4%，原源 0%）。
    add "$T" cap_rep      8 "--set ml.extra_factors=[cap_log_rep]"
    # V8 恢复 cv_folds=4（**修正我自己造成的回归**）：服务器上有 64 核时，把
    #    cv_folds 从 4 降到 2 只是为省本机时间；但 tree_count_selection=
    #    walk_forward_median 的稳健性正依赖折数——2 折的"中位数"只是两个估计值
    #    的均值，噪声明显更大。这一变体检验"树数选择是否被 2 折劣化"。
    add "$T" cv4          8 "--set ml.cv_folds=4"
    # V9 冗余维度裁剪（第一性原理：SNR≈1% 时减少噪声维度 > 增加容量）
    #    实测 109 列里 5 列为"轨内常数或完全重复"：
    #      f_is_688 / f_is_300（分轨后是常数）、f_gap_1（≡f_gap）、
    #      f_vol_skew（≡f_vol_change）、f_limit_streak（≡f_limit_up_flag）
    #    后置裁剪（缓存之后），不改缓存指纹。
    add "$T" dedup        8 "--set ml.drop_features_extra=[f_is_688,f_is_300,f_gap_1,f_vol_skew,f_limit_streak]"
    # V10 回退行业编码正则化（**补上我自己改动的对照**）：cat_smooth/max_cat_threshold/
    #     min_data_per_group 三参数是我 2026-10-23 改的，当时只在**离线 IC** 上
    #     证了 +6.3%（f_industry_code gain 40.1%→25%）。但今天已实测到 IC 与
    #     **净 top-K alpha 会反向**，所以必须补一个"回到默认值"的对照：
    #     若 no_reg 的 IC 更低但 alpha 更高，说明正则化在削弱真正有用的行业信息。
    add "$T" no_reg       8 "--set ml.lgb_params.cat_smooth=10 --set ml.lgb_params.max_cat_threshold=32 --set ml.lgb_params.min_data_per_group=100"

    # ===== 2026-10-26 追加：动量/风格暴露三变体 =====
    # 动机（当日重大发现）：模型与近 60 日涨跌相关 -0.434（学反转），而 2026-08
    # 之后市场切换到强势股抱团 -> 模型系统性做空动量。34 个交易日统计：涨停股的
    # 模型分位中位数仅 29.7%（无关应为 50%），38.4% 落在最低 20% 档（p=0.0000）。
    # 时间趋势在恶化（7月底 62~69% -> 10月 11~30%）。
    #
    # V11 no_mom：移除长效动量/趋势位置特征，保留短期反转（f_ret_1/5/20）。
    add "$T" no_mom      8 "--set ml.drop_features_extra=[f_ret_60,f_ret_120,f_momentum_20_60,f_mom_20_5,f_dist_low_250,f_dist_high_250,f_mom_accel,f_mom_stability]"
    # V12 mom_neutral：标签对 f_ret_60 做逐日截面 OLS 残差化（新增配置 residual_neutral_cols）
    add "$T" mom_neutral  8 "--set ml.residual_neutral_cols=[f_ret_60]"
    # V13 sz_mom_neutral：市值 + 动量双中性化（最纯的 alpha 检验）
    add "$T" sz_mom_neutral 8 "--set ml.residual_neutral_cols=[f_market_cap_log,f_ret_60]"
done

# ---------- 3. 限并发投放 ----------
# ⚠️ 并发计数**不能**用 `pgrep -fc "server_grid.py --track"`：
#    feature_workers>1 时每个任务会 fork 出 N 个 worker，命令行与父进程**完全一致**，
#    会被重复计数（1 个任务数成 9 个）→ 门控永远认为已满 → 矩阵一个都不会启动。
#    改为只数「pid 文件里还活着的任务」，一个任务一个文件。
count_running() {
    local n=0
    for pf in "$OUT"/*.pid; do
        [ -e "$pf" ] || continue
        local p
        p=$(cat "$pf" 2>/dev/null)
        [ -n "$p" ] && kill -0 "$p" 2>/dev/null && n=$((n + 1))
    done
    echo "$n"
}

running=$(count_running)
launched=0
skipped=0
for spec in "${JOBS[@]}"; do
    IFS='|' read -r T N TH EXTRA <<< "$spec"
    RES="$OUT/results/${T}__${N}.json"
    PIDF="$OUT/${T}__${N}.pid"

    if [ -f "$RES" ]; then
        echo "  [skip] $T/$N 已有结果"; skipped=$((skipped+1)); continue
    fi
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
        echo "  [skip] $T/$N 已在运行 (pid $(cat "$PIDF"))"; skipped=$((skipped+1)); continue
    fi

    while [ "$(count_running)" -ge "$CONC" ]; do
        sleep 20
    done

    echo "  [run ] $T/$N $EXTRA"
    # shellcheck disable=SC2086
    bash scripts/server_run.sh "$T" "$N" "$TH" $EXTRA
    launched=$((launched+1))
    sleep 25          # 错峰：避免同时读缓存造成 IO 尖峰
done

echo "[batch] 投放 $launched 个，跳过 $skipped 个"
echo "[batch] 进度: ls $OUT/results/"
ls -1 "$OUT/results/" 2>/dev/null | sed 's/^/  /'
