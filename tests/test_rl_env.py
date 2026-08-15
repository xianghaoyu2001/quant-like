"""RL env 时序回归测试（2026-08-13 根因修复）。

历史：RL"常数输出等权化、整年回测 -13.7pp"（commit 520777f）被归因为"无决策价值"，
但根因是 env.step 的时序 bug——reward 用 returns[t+1]，与观测 scores[t] 错位一期
（scores[t] 预测 returns[t]，reward 却给 returns[t+1]），PPO 学不到映射。
本测试用强信号合成数据锁定：正确时序下 PPO 必须学到"高分重仓"。
"""
from __future__ import annotations

import numpy as np

from aiq.rl.env import PortfolioEnv
from aiq.rl.position_adjust import decode_target_weights

N = 5
MAX_W = 0.3


def _strong_data():
    """确定性强信号：股票0 每天 +1.5%、股票4 每天 -1.5%，排序稳定。"""
    T = 1000
    returns = np.zeros((T, N), dtype=np.float32)
    scores = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        for i in range(N):
            returns[t, i] = 0.015 * (N - 1 - i) / (N - 1) * 2 - 0.015
            scores[t, i] = (N - 1 - i) / (N - 1)
    market = returns.mean(axis=1)
    return returns, scores, market


def test_step_reward_uses_returns_t_not_t_plus_1():
    """reward 用决策日 t 的收益 returns[t]，不是错位的 returns[t+1]。"""
    returns, scores, market = _strong_data()
    env = PortfolioEnv(returns, scores, market, max_weight=MAX_W,
                       lambda_drawdown=0.0, lambda_turnover=0.0,
                       lambda_cvar=0.0, lambda_tracking=0.0,
                       fee_rate=0.0, start_frac=0.0)
    env.reset()
    # 重仓股票0（最高分）：动作 [MAX_W, 0, 0, 0, 0]
    action = np.array([MAX_W, 0, 0, 0, 0], dtype=np.float32)
    _, reward, _, _, _ = env.step(action)
    # 决策日 0 的收益 = returns[0]：port_ret = MAX_W * returns[0,0]（decode 后单只
    # 权重顶满 max_weight=0.3，cash=0.7），excess = port_ret - market[0]。
    # market[0]=returns[0].mean()=0，故 reward 应精确等于 0.3*0.015=0.0045。
    # 关键：这是 returns[t]（决策日0）的贡献，不是错位的 returns[t+1]（决策日1）。
    assert abs(reward - 0.0045) < 1e-4, \
        f"reward 应=0.3*returns[0,0]=0.0045（时序正确），实际 {reward:.4f}"


def test_ppo_learns_high_score_heavyweight():
    """强信号下 PPO 学到高分重仓（锁定时序修复）。"""
    from stable_baselines3 import PPO
    returns, scores, market = _strong_data()
    env = PortfolioEnv(returns, scores, market, max_weight=MAX_W,
                       lambda_drawdown=0.0, lambda_turnover=0.0,
                       lambda_cvar=0.0, lambda_tracking=0.0,
                       fee_rate=0.0, start_frac=0.0)
    model = PPO("MlpPolicy", env, verbose=0, n_steps=256, batch_size=128,
                device="cpu", seed=42)
    model.learn(total_timesteps=120_000)
    obs, _ = env.reset()
    action, _ = model.predict(obs, deterministic=True)
    w = decode_target_weights(action, N, MAX_W)
    # 股票0（最高分）权重应显著高于股票4（最低分）
    assert w[1] > w[5] * 3, f"未学到高分重仓，权重={np.round(w, 3)}"
