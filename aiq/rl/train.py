"""PPO 训练（stable-baselines3）+ OOS 评估门槛（P1-2.8）。

GPU：torch 为 CUDA 版时 device='cuda'（SB3 自动把 obs 转 GPU 张量）；
向量化：n_envs 个并行 PortfolioEnv（随机起点，样本多样性），
n_steps 提升到 1024 → 每轮 rollout = n_envs × n_steps。

训练完成后用尾部窗口（模型未见过的最近 20% 日期）做确定性回放评估：
5 个 seed 的中位数年化收益低于 rl.oos_min_annual_return（默认 0.0）时
不保存新模型，保留现有模型——防止"训练即退化"的 PPO 覆盖实盘仓位建议
（单次回放方差大，中位数比单点稳）。
"""

from __future__ import annotations

import logging
import statistics
from pathlib import Path

import numpy as np

from aiq.rl.env import PortfolioEnv, evaluate_policy

logger = logging.getLogger(__name__)


def train(returns: np.ndarray, scores: np.ndarray, market_ret: np.ndarray,
          cfg: dict, save_dir: Path, version: str,
          timesteps: int = 300_000,
          mkt_ret20: np.ndarray | None = None,
          mkt_vol20: np.ndarray | None = None) -> str | None:
    """训练 PPO 并保存，返回模型路径；OOS 评估不达标返回 None（不覆盖旧模型）。
    mkt_ret20/mkt_vol20: (T,) 市场 20 日动量/波动（P：牛熊 regime 观测）。"""
    rl = cfg["rl"]

    def _make_env(seed: int) -> PortfolioEnv:
        return PortfolioEnv(returns=returns, scores=scores, market_ret=market_ret,
                            max_weight=rl["max_weight"],
                            lambda_drawdown=rl["lambda_drawdown"],
                            lambda_turnover=rl["lambda_turnover"],
                            fee_rate=rl.get("fee_rate", 0.0013),
                            seed=seed,
                            lambda_cvar=float(rl.get("lambda_cvar", 0.2)),
                            lambda_tracking=float(rl.get("lambda_tracking", 0.0)),
                            start_frac=float(rl.get("start_frac", 0.5)),
                            mkt_ret20=mkt_ret20, mkt_vol20=mkt_vol20)

    n_envs = max(1, int(rl.get("n_envs", 8)))
    from stable_baselines3.common.vec_env import DummyVecEnv
    env = DummyVecEnv([lambda s=int(rl["seed"]) + i: _make_env(s)
                       for i in range(n_envs)])

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        dev_desc = (f"GPU({torch.cuda.get_device_name(0)})" if device == "cuda"
                    else "CPU（未装 CUDA 版 torch）")
    except Exception:  # noqa: BLE001
        dev_desc = device
    logger.info("PPO 训练设备: %s（n_envs=%d）", dev_desc, n_envs)

    from stable_baselines3 import PPO
    model = PPO(
        "MlpPolicy", env, verbose=1, seed=int(rl["seed"]),
        n_steps=int(rl.get("n_steps", 1024)),
        batch_size=int(rl.get("batch_size", 256)),
        n_epochs=int(rl.get("n_epochs", 10)),
        gamma=float(rl.get("gamma", 0.99)),
        gae_lambda=float(rl.get("gae_lambda", 0.95)),
        device=device,
    )
    model.learn(total_timesteps=timesteps)

    # OOS 评估：尾部 20% 日期（训练窗口之外）确定性回放，5 seed 取中位数
    n = returns.shape[0]
    split = int(n * 0.8)
    gate = float(rl.get("oos_min_annual_return", 0.0))
    if split >= max(20, n * 0.2) and n - split >= 20:
        annuals = []
        for s in range(5):
            ev = evaluate_policy(model, returns[split:], scores[split:],
                                 market_ret[split:], rl["max_weight"],
                                 fee_rate=rl.get("fee_rate", 0.0013),
                                 seed=int(rl["seed"]) + s * 101)
            annuals.append(ev["annual_return"])
        med = float(statistics.median(annuals))
        logger.info("RL OOS 评估(5 seed): %s → 中位数年化 %.2f%%",
                    [f"{a * 100:.1f}%" for a in annuals], med * 100)
        if med < gate:
            logger.warning(
                "RL OOS 中位数年化 %.2f%% 低于门槛 %.2f%%，放弃保存新模型（保留现有）",
                med * 100, gate * 100)
            return None
    else:
        logger.warning("OOS 窗口过短，跳过门槛评估（照常保存）")

    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / f"ppo_{version}"
    model.save(path)
    # P（重写）：obs 协议版本化——随模型保存 meta 文件，推理侧直接读取协议号，
    # 不再靠观测维度猜测（旧实现 2n+2/2n+3/2n+5 三协议维度推断是补丁式演化）。
    # 协议号：1=基础(w+score+mkt) 2=+横截面离散度 3=+市场动量/波动（当前）
    import json as _json
    try:
        meta = {"obs_protocol": 3,
                "obs_dim": int(model.observation_space.shape[0]),
                "n_syms": n_envs and model.action_space.shape[0]}
        (save_dir / f"ppo_{version}.meta.json").write_text(
            _json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        logger.warning("PPO meta 写入失败（推理侧将按维度兼容）: %s", e)
    logger.info("PPO 模型已保存: %s", path)
    return str(path)
