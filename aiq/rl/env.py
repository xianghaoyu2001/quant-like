"""RL 环境：组合再平衡。

纪律（防未来函数）：
  - 状态只用 <=T 的观测（历史收益、评分、当前权重）。
  - 动作在 T 处设定目标权重，影响 T+1 起。
  - 奖励用 T+1 已实现收益，扣减市场超额基准、交易费用、净值回撤与换手惩罚（P1-4）。

P1-2.8 增强：
  - 观察扩展：权重 + 评分 + 市场收益 + 当日横截面离散度（训练=候选池评分 std，
    推理=全市场涨跌 std，同为"市场离散度"代理；obs 维度 2n+3，奇数可辨识）。
  - 奖励细化：滚动窗口回撤（不再从训练起点算全历史 peak）、CVaR 尾部惩罚、
    跟踪误差惩罚（可配置关闭）。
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
                 fee_rate: float = 0.0013, seed: int = 42,
                 lambda_cvar: float = 0.2, lambda_tracking: float = 0.0,
                 dd_window: int = 60, cvar_window: int = 20,
                 start_frac: float = 0.5,
                 mkt_ret20: np.ndarray | None = None,
                 mkt_vol20: np.ndarray | None = None):
        """returns: (T, n) 每只候选股日收益；scores: (T, n) 每日评分；
        market_ret: (T,) 市场收益。fee_rate: 单边交易费用率（佣金+滑点近似）。
        lambda_cvar: 尾部损失惩罚系数；lambda_tracking: 跟踪误差惩罚系数；
        dd_window: 滚动回撤窗口；cvar_window: CVaR 样本窗口。
        start_frac: >0 时 reset 从 [0, T*start_frac) 随机起点开始（向量化训练
        样本多样性用；评估保持 start_frac=0 从 0 开始确定性回放）。
        mkt_ret20/mkt_vol20: (T,) 市场 20 日动量/波动（牛熊 regime 观测；
        P 重写后为必选语义——缺失传零数组即可，不再提供"兼容默认"）。"""
        super().__init__()
        self.returns = np.asarray(returns, dtype=np.float32)
        self.scores = np.asarray(scores, dtype=np.float32)
        self.market = np.asarray(market_ret, dtype=np.float32)
        self.T, self.n = self.returns.shape
        self.max_weight = max_weight
        self.lambdas = (lambda_drawdown, lambda_turnover, lambda_cvar, lambda_tracking)
        self.fee_rate = fee_rate
        self.dd_window = dd_window
        self.cvar_window = cvar_window
        self.start_frac = float(start_frac)
        self.mkt_ret20 = (np.zeros(self.T, dtype=np.float32) if mkt_ret20 is None
                          else np.asarray(mkt_ret20, dtype=np.float32))
        self.mkt_vol20 = (np.zeros(self.T, dtype=np.float32) if mkt_vol20 is None
                          else np.asarray(mkt_vol20, dtype=np.float32))

        # obs = 权重(含现金 n+1) + 评分(n) + 市场收益(1) + 离散度(1) + 市场动量(1) + 市场波动(1)
        obs_dim = (self.n + 1) + self.n + 2 + 2
        self.observation_space = spaces.Box(low=-10, high=10, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(low=0.0, high=max_weight, shape=(self.n,), dtype=np.float32)

        self.t = 0
        self.weights = np.zeros(self.n + 1, dtype=np.float32)  # [cash, *stocks]
        self.weights[0] = 1.0
        self.nav = 1.0
        self.nav_history: list[float] = []
        self.ret_history: list[float] = []
        self.excess_history: list[float] = []
        self.rng = np.random.default_rng(seed)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.start_frac > 0 and self.T > 10:
            # 向量化训练：每次 reset 随机起点（避免所有并行 env 跑同一段轨迹）
            hi = max(1, int(self.T * self.start_frac))
            self.t = int(self.rng.integers(0, hi))
        else:
            self.t = 0
        self.weights = np.zeros(self.n + 1, dtype=np.float32)
        self.weights[0] = 1.0
        self.nav = 1.0
        self.nav_history = []
        self.ret_history = []
        self.excess_history = []
        return self._obs(), {}

    def _obs(self) -> np.ndarray:
        s = self.scores[self.t] if self.t < self.T else np.zeros(self.n, dtype=np.float32)
        m = np.array([self.market[self.t] if self.t < self.T else 0.0], dtype=np.float32)
        # 横截面离散度：当日候选池评分 std（推理侧用全市场涨跌 std 代理）
        cs = float(np.std(s)) if self.t < self.T else 0.0
        # 市场 20 日动量/波动（P：牛熊 regime 观测；训练=沪深300，推理同源）
        mr = float(self.mkt_ret20[self.t]) if self.t < self.T else 0.0
        mv = float(self.mkt_vol20[self.t]) if self.t < self.T else 0.0
        return np.concatenate([self.weights, s, m, [cs], [mr], [mv]]).astype(np.float32)

    def step(self, action: np.ndarray):
        assert self.t < self.T, "env 已终止"
        from aiq.rl.position_adjust import decode_target_weights
        w_new = decode_target_weights(action, self.n, self.max_weight)

        # T+1 已实现收益：超额 = 组合收益 - 市场收益（防学"满仓高 beta"）。
        # P（2026-08-13 时序 bug 修复）：returns[j] 定义为"决策日 j 的下一期收益"
        # （train_rl._build_daily_pool 里 returns[j]=close[dates[j+1]]/close[dates[j]]），
        # 故决策日 t 的动作应获得 returns[t]，而非 returns[t+1]。旧实现 returns[t+1]
        # 使 reward 与观测 scores[t] 错位一期——分数预测 A 期收益、reward 却给
        # B 期收益，PPO 学不到映射、退化为等权（诊断 diag_rl_timing.py 实证：
        # 完美可预测数据上学到 [0.3,0.3,0,0] 而非重仓最高分股）。同时 terminated
        # 边界从 T-1 修正为 T，让最后一期决策也正确获得收益。
        r_next = self.returns[self.t]
        port_ret = float(w_new[1:].dot(r_next))
        excess = port_ret - float(self.market[self.t])

        # 净值与滚动窗口回撤（P1-2.8：不再从训练起点算全历史 peak）
        self.nav *= 1.0 + port_ret
        self.nav_history.append(self.nav)
        self.ret_history.append(port_ret)
        self.excess_history.append(excess)
        win = self.nav_history[-self.dd_window:]
        peak_win = max(win)
        dd = (peak_win - self.nav) / peak_win if peak_win > 0 else 0.0
        dd_pen = self.lambdas[0] * dd

        # 交易费用（佣金+滑点近似）与换手惩罚
        turnover = float(np.abs(w_new[1:] - self.weights[1:]).sum())
        cost = turnover * self.fee_rate
        turn_pen = self.lambdas[1] * turnover

        # CVaR 尾部惩罚（P1-2.8）：最近 cvar_window 期最差 5% 收益
        cvar_pen = 0.0
        if self.lambdas[2] > 0 and len(self.ret_history) >= 5:
            tail = np.sort(self.ret_history[-self.cvar_window:])[:max(1, len(self.ret_history[-self.cvar_window:]) // 20)]
            cvar_pen = self.lambdas[2] * abs(float(tail.mean())) if len(tail) else 0.0

        # 跟踪误差惩罚（P1-2.8）：最近 20 期超额收益 std
        track_pen = 0.0
        if self.lambdas[3] > 0 and len(self.excess_history) >= 10:
            te = float(np.std(self.excess_history[-20:]))
            track_pen = self.lambdas[3] * te

        reward = excess - cost - dd_pen - turn_pen - cvar_pen - track_pen

        self.weights = w_new
        self.t += 1
        terminated = self.t >= self.T
        truncated = False
        return self._obs(), float(reward), bool(terminated), truncated, {}


def evaluate_policy(model, returns: np.ndarray, scores: np.ndarray,
                    market_ret: np.ndarray, max_weight: float,
                    fee_rate: float = 0.0013, seed: int = 42) -> dict:
    """OOS 确定性回放评估（P1-2.8 训练门槛用）：返回净值指标。

    P（2026-08-07 HuntSignals）：显式 start_frac=0——构造默认 0.5 会让评估从
    随机起点起步：5 seed 评 5 个不同随机子段，中位数年化失真、训练门槛判定
    不可信（自述"评估保持从 0 确定性回放"此前未生效）。
    """
    env = PortfolioEnv(returns=returns, scores=scores, market_ret=market_ret,
                       max_weight=max_weight, fee_rate=fee_rate, seed=seed,
                       start_frac=0.0)
    obs, _ = env.reset()
    navs = [1.0]
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        navs.append(env.nav)
        done = terminated or truncated
    navs = np.asarray(navs, dtype=float)
    rets = np.diff(navs) / navs[:-1]
    total = float(navs[-1] / navs[0] - 1)
    years = max(len(rets) / 252.0, 1e-9)
    annual = float((navs[-1] / navs[0]) ** (1 / years) - 1)
    vol = float(np.std(rets, ddof=1) * np.sqrt(252)) if len(rets) > 1 else 0.0
    sharpe = annual / vol if vol > 1e-9 else 0.0
    peak = np.maximum.accumulate(navs)
    mdd = float((navs / peak - 1).min())
    return {"total_return": total, "annual_return": annual, "sharpe": sharpe,
            "max_drawdown": mdd, "n_days": len(rets)}
