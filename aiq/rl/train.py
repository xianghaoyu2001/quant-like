"""PPO 训练（stable-baselines3）。"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from aiq.rl.env import PortfolioEnv

logger = logging.getLogger(__name__)


def train(returns: np.ndarray, scores: np.ndarray, market_ret: np.ndarray,
          cfg: dict, save_dir: Path, version: str, timesteps: int = 60_000) -> str:
    """训练 PPO 并保存，返回模型路径。"""
    env = PortfolioEnv(returns=returns, scores=scores, market_ret=market_ret,
                       max_weight=cfg["rl"]["max_weight"],
                       lambda_drawdown=cfg["rl"]["lambda_drawdown"],
                       lambda_turnover=cfg["rl"]["lambda_turnover"],
                       fee_rate=cfg["rl"].get("fee_rate", 0.0013),
                       seed=cfg["rl"]["seed"])
    from stable_baselines3 import PPO
    model = PPO("MlpPolicy", env, verbose=1, seed=cfg["rl"]["seed"], n_steps=512)
    model.learn(total_timesteps=timesteps)
    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / f"ppo_{version}"
    model.save(path)
    logger.info("PPO 模型已保存: %s", path)
    return str(path)
