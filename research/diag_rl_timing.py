"""RL 时序 bug 诊断：合成数据验证 PPO 能否学到"高分重仓"。

可证伪实验：合成数据里 score 与 return 强正相关（排序稳定），最优策略明显是
"重仓最高分股"。若 env.step 时序正确（决策日 t 用 returns[t]），PPO 应学到高分重仓；
若时序错位（用 returns[t+1]），reward 与 score 错位一期，PPO 退化为等权/随机。

这是对历史结论"RL 常数输出等权化、整年回测 -13.7pp"的根因排查。
运行：python research/diag_rl_timing.py
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from aiq.rl.env import PortfolioEnv  # noqa: E402
from aiq.rl.position_adjust import decode_target_weights  # noqa: E402

N = 5
T = 800
MAX_W = 0.3


def build_data(seed: int = 0):
    """score 与 return 强正相关：股票 0 分数最高、收益最高，股票 4 最低。"""
    rng = np.random.default_rng(seed)
    returns = np.zeros((T, N), dtype=np.float32)
    scores = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        for i in range(N):
            # 日均收益：股票0 +0.6%，股票4 -0.4%，线性递减，加噪声
            returns[t, i] = 0.0015 * (N - 1 - i) + rng.normal(0, 0.008)
            scores[t, i] = (N - 1 - i) / (N - 1)  # 稳定排名：0→1.0, 4→0.0
    market = returns.mean(axis=1)
    return returns, scores, market


def main() -> int:
    from stable_baselines3 import PPO

    returns, scores, market = build_data()
    # 每期收益的排序：股票0 应显著最高
    print(f"各股日均收益（应递减）: {returns.mean(axis=0)}")

    env = PortfolioEnv(returns, scores, market, max_weight=MAX_W,
                       lambda_drawdown=0.0, lambda_turnover=0.05,
                       lambda_cvar=0.0, lambda_tracking=0.0,
                       fee_rate=0.0005, start_frac=0.0)
    model = PPO("MlpPolicy", env, verbose=0, n_steps=256, batch_size=128,
                device="cpu", seed=42)
    model.learn(total_timesteps=60_000)

    # 学到的策略：确定性输出，从空仓 reset
    obs, _ = env.reset()
    action, _ = model.predict(obs, deterministic=True)
    w = decode_target_weights(action, N, MAX_W)
    print(f"\n学到的目标权重（应重仓股票0）: {np.round(w[1:], 3)}  现金={w[0]:.3f}")
    top = int(np.argmax(w[1:]))
    print(f"最高权重给了股票 {top}（预期 0）")
    # 判定：最高分股（股票0=w[1]）权重应显著高于最低分股（股票4=w[5]）
    if w[1] > w[5] * 3:
        print("✓ 学到高分重仓——RL 时序正确")
    else:
        print("✗ 退化为等权/未学到信号——RL 时序存在 bug")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
