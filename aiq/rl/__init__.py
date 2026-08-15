"""RL 仓位建议（PPO）——2026-08-13 恢复归档模块。

历史：commit 23ce0c4 曾将本包整体归档删除（520777f 记录"A/B 证实无决策价值：
常数输出等权化，整年回测 -13.7pp"），但 README/config/dashboard/scripts 仍引用，
导致 smoke_test / eval_rl_oos ImportError。本包恢复使全功能链路可用；
实盘决策层仍以 signals.aggregator 否决制（ML 唯一决策量）为准，RL 仅作为
可选的仓位建议评估通道（rl_mode 语义待接线确认）。
"""
