"""RL 环境：组合再平衡。

纪律（防未来函数）：
  - 状态只用 <=T 的观测（历史收益、评分、当前权重）。
  - 动作在 T 处设定目标权重，影响 T+1 起。
  - 奖励用 T+1 已实现收益，扣减市场超额基准、交易费用、净值回撤与换手惩罚（P1-4）。
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class PortfolioEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, returns: np.ndarray, scores: np.ndarray,
                 market_ret: np.ndarray, max_weight: float = 0.3,
                 lambda_drawdown: float = 1.0, lambda_turnover: float = 0.3,
                 fee_rate: float = 0.0013, seed: int = 42):
        """returns: (T, n) 每只候选股日收益；scores: (T, n) 每日评分；
        market_ret: (T,) 市场收益。fee_rate: 单边交易费用率（佣金+滑点近似）。"""
        super().__init__()
        self.returns = np.asarray(returns, dtype=np.float32)
        self.scores = np.asarray(scores, dtype=np.float32)
        self.market = np.asarray(market_ret, dtype=np.float32)
        self.T, self.n = self.returns.shape
        self.max_weight = max_weight
        self.lambdas = (lambda_drawdown, lambda_turnover)
        self.fee_rate = fee_rate

        n_feat = self.n + 1  # 权重(含现金) + 评分 + 市场因子
        obs_dim = (self.n + 1) + self.n + 1
        self.observation_space = spaces.Box(low=-10, high=10, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(low=0.0, high=max_weight, shape=(self.n,), dtype=np.float32)

        self.t = 0
        self.weights = np.zeros(self.n + 1, dtype=np.float32)  # [cash, *stocks]
        self.weights[0] = 1.0
        self.nav = 1.0
        self.peak_nav = 1.0
        self.rng = np.random.default_rng(seed)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        self.weights = np.zeros(self.n + 1, dtype=np.float32)
        self.weights[0] = 1.0
        self.nav = 1.0
        self.peak_nav = 1.0
        return self._obs(), {}

    def _obs(self) -> np.ndarray:
        s = self.scores[self.t] if self.t < self.T else np.zeros(self.n, dtype=np.float32)
        m = np.array([self.market[self.t] if self.t < self.T else 0.0], dtype=np.float32)
        return np.concatenate([self.weights, s, m]).astype(np.float32)

    def step(self, action: np.ndarray):
        assert self.t < self.T - 1, "env 已终止"
        # 目标权重：与推理侧 decode_target_weights 完全一致（Codex P1 修复权重压缩）
        from aiq.rl.position_adjust import decode_target_weights
        w_new = decode_target_weights(action, self.n, self.max_weight)

        # T+1 已实现收益：超额 = 组合收益 - 市场收益（防学"满仓高 beta"）
        r_next = self.returns[self.t + 1]
        port_ret = float(w_new[1:].dot(r_next))
        excess = port_ret - float(self.market[self.t + 1])

        # 净值与回撤惩罚：跟踪真实净值曲线（非单期收益峰值）
        self.nav *= 1.0 + port_ret
        self.peak_nav = max(self.peak_nav, self.nav)
        dd = (self.peak_nav - self.nav) / self.peak_nav if self.peak_nav > 0 else 0.0
        dd_pen = self.lambdas[0] * dd

        # 交易费用（佣金+滑点近似）与换手惩罚
        turnover = float(np.abs(w_new[1:] - self.weights[1:]).sum())
        cost = turnover * self.fee_rate
        turn_pen = self.lambdas[1] * turnover

        reward = excess - cost - dd_pen - turn_pen

        self.weights = w_new
        self.t += 1
        terminated = self.t >= self.T - 1
        truncated = False
        return self._obs(), float(reward), bool(terminated), truncated, {}
