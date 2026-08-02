"""PPO 训练（stable-baselines3）+ OOS 评估门槛（P1-2.8）。

训练完成后用尾部窗口（模型未见过的最近 20% 日期）做确定性回放评估：
年化收益低于 rl.oos_min_annual_return（默认 0.0 = 要求不亏钱）时不保存
新模型，保留现有模型——防止"训练即退化"的 PPO 覆盖实盘仓位建议。
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from aiq.rl.env import PortfolioEnv, evaluate_policy

logger = logging.getLogger(__name__)


def train(returns: np.ndarray, scores: np.ndarray, market_ret: np.ndarray,
          cfg: dict, save_dir: Path, version: str, timesteps: int = 60_000) -> str | None:
    """训练 PPO 并保存，返回模型路径；OOS 评估不达标返回 None（不覆盖旧模型）。"""
    rl = cfg["rl"]
    env = PortfolioEnv(returns=returns, scores=scores, market_ret=market_ret,
                       max_weight=rl["max_weight"],
                       lambda_drawdown=rl["lambda_drawdown"],
                       lambda_turnover=rl["lambda_turnover"],
                       fee_rate=rl.get("fee_rate", 0.0013),
                       seed=rl["seed"],
                       lambda_cvar=float(rl.get("lambda_cvar", 0.2)),
                       lambda_tracking=float(rl.get("lambda_tracking", 0.0)))
    from stable_baselines3 import PPO
    # CUDA 自动加速：torch 为 cu 版且 GPU 可用时 PPO 自动跑在 GPU（device=auto），
    # CPU 版 torch 则自动回退 CPU，无需改动。
    try:
        import torch
        _dev = "GPU(" + torch.cuda.get_device_name(0) + ")" if torch.cuda.is_available() else "CPU"
        logger.info("PPO 训练设备: %s", _dev)
    except Exception:  # noqa: BLE001
        pass
    model = PPO("MlpPolicy", env, verbose=1, seed=rl["seed"], n_steps=512)
    model.learn(total_timesteps=timesteps)

    # OOS 评估：尾部 20% 日期（训练窗口之外）确定性回放
    n = returns.shape[0]
    split = int(n * 0.8)
    gate = float(rl.get("oos_min_annual_return", 0.0))
    if split >= max(20, n * 0.2) and n - split >= 20:
        ev = evaluate_policy(model, returns[split:], scores[split:],
                             market_ret[split:], rl["max_weight"],
                             fee_rate=rl.get("fee_rate", 0.0013), seed=rl["seed"])
        logger.info("RL OOS 评估: %s", ev)
        if ev["annual_return"] < gate:
            logger.warning(
                "RL OOS 年化 %.2f%% 低于门槛 %.2f%%，放弃保存新模型（保留现有）",
                ev["annual_return"] * 100, gate * 100)
            return None
    else:
        logger.warning("OOS 窗口过短，跳过门槛评估（照常保存）")

    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / f"ppo_{version}"
    model.save(path)
    logger.info("PPO 模型已保存: %s", path)
    return str(path)
