"""RL 环境防泄漏：状态只用 <=T 数据，奖励用 T+1 起已实现收益。"""

from __future__ import annotations

import numpy as np

from aiq.rl.env import PortfolioEnv


def _env():
    rng = np.random.default_rng(0)
    T, n = 120, 5
    returns = rng.normal(0.0005, 0.02, (T, n))
    scores = rng.uniform(0, 1, (T, n))
    market = rng.normal(0, 0.01, T)
    return PortfolioEnv(returns, scores, market, seed=1), returns, scores, market


def test_obs_at_t_has_no_future():
    env, returns, scores, _ = _env()
    obs, _ = env.reset()
    env.t = 10
    obs = env._obs()
    # 观测维度 = 权重(n+1) + 评分(n) + 市场(1) + 离散度(1) + 市场动量/波动(2)（协议 3）
    assert obs.shape == (env.n + 1 + env.n + 4,)
    # 评分部分必须来自 t=10（不是 t+1 的评分）
    score_part = obs[env.n + 1: env.n + 1 + env.n]
    assert np.allclose(score_part, scores[10])
    # 离散度 = 当日评分 std（<=T 数据）
    cs = obs[2 * env.n + 2]
    assert np.isclose(cs, float(np.std(scores[10])), atol=1e-6)


def test_reward_uses_next_period_returns():
    env, returns, _, market = _env()
    env.reset()
    env.t = 5
    action = np.full(env.n, 0.5)
    prev_weights = env.weights.copy()
    nav0 = env.nav
    _, reward, _, _, _ = env.step(action)
    # 复刻 env.step 的完整奖励计算（P1-4：超额 + 费用 + 回撤 + 换手；
    # P1-2.8：滚动窗口回撤/CVaR/跟踪误差在历史不足时为零）
    from aiq.rl.position_adjust import decode_target_weights
    w_new = decode_target_weights(action, env.n, env.max_weight)
    port_ret = float(w_new[1:].dot(returns[6]))
    excess = port_ret - float(market[6])
    nav = nav0 * (1.0 + port_ret)
    # 滚动回撤：历史仅一期，窗口内 peak=nav → dd=0；CVaR/跟踪误差历史不足 → 0
    dd = 0.0
    turnover = float(np.abs(w_new[1:] - prev_weights[1:]).sum())
    expected = (excess - turnover * env.fee_rate
                - env.lambdas[0] * dd - env.lambdas[1] * turnover)
    assert np.isclose(reward, expected, atol=1e-6)


def test_env_terminates_cleanly():
    env, _, _, _ = _env()
    obs, _ = env.reset()
    done = False
    steps = 0
    while not done:
        obs, r, done, truncated, info = env.step(np.full(env.n, 0.5))
        steps += 1
        assert steps < env.T, "环境应在 T 内终止"
