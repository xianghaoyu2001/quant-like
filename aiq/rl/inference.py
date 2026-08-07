"""RL 推理单点（P 重写）：PPO 模型加载 → obs 协议 → 目标权重 → 调仓建议。

旧实现（已废弃）：stages._rl_advise 与 scripts/eval_rl_oos 各写一份 obs 构造
（维度推断 + 三段协议特判），是"复制旧逻辑改参数"的典型——协议演进必漂移。
重写：协议版本化（meta.json 显式存储），obs 构造唯一实现，两处共用。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def load_rl_model(model_dir: Path) -> tuple:
    """加载最新 PPO 模型，返回 (model, path, protocol, n_syms)。

    protocol: 1=基础(w+score+mkt) 2=+横截面离散度 3=+市场动量/波动（当前）。
    协议号优先读 <zip>.meta.json（训练侧写入）；无 meta（旧模型）按维度推断。
    """
    zips = sorted(model_dir.glob("ppo_*.zip")) if model_dir.exists() else []
    if not zips:
        return None, None, None, None
    from stable_baselines3 import PPO
    try:
        # 推理端固定 CPU（冻结包无 CUDA DLL；训练在开发 venv 用 GPU）
        model = PPO.load(str(zips[-1]), device="cpu")
    except Exception as e:  # noqa: BLE001
        logger.warning("RL 模型加载失败: %s", e)
        return None, None, None, None
    n = int(model.action_space.shape[0])
    obs_dim = int(model.observation_space.shape[0])
    protocol = None
    try:
        meta_f = Path(str(zips[-1]) + ".meta.json")
        if meta_f.exists():
            protocol = int(json.loads(meta_f.read_text(encoding="utf-8"))
                           .get("obs_protocol", 0))
    except Exception as _e:  # noqa: BLE001
        logger.warning("PPO meta 读取失败（按维度推断协议）: %s", _e)
    if not protocol:
        protocol = 3 if obs_dim == 2 * n + 5 else (2 if obs_dim == 2 * n + 3 else 1)
    return model, zips[-1], protocol, n


def build_obs(protocol: int, n: int, w_cur: np.ndarray, scores: np.ndarray,
              market_ret: float, cs: float,
              mkt_ret20: float | None = None,
              mkt_vol20: float | None = None) -> np.ndarray:
    """按协议构造观测向量（训练 env 与推理共用同一顺序，单点实现）。"""
    parts: list = [w_cur, scores, np.array([market_ret], dtype=np.float32)]
    if protocol >= 2:
        parts.append(np.array([cs], dtype=np.float32))
    if protocol >= 3:
        parts.append(np.array([mkt_ret20 if mkt_ret20 is not None else 0.0],
                              dtype=np.float32))
        parts.append(np.array([mkt_vol20 if mkt_vol20 is not None else 0.0],
                              dtype=np.float32))
    return np.concatenate(parts).astype(np.float32)


def rl_target_weights(cfg: dict, store, recs: list[dict],
                      snapshot: pd.DataFrame) -> dict[str, float]:
    """PPO 目标权重建议（stages 与 eval_rl_oos 共用；失败返回 {}）。

    recs: combine 输出（含 symbol/final_score/ml_score）；snapshot: 当日快照。
    """
    model_dir = Path(cfg["paths"]["data_dir"]) / "models"
    if not cfg["rl"].get("enabled", True):
        return {}
    model, zpath, protocol, n = load_rl_model(model_dir)
    if model is None:
        return {}
    try:
        prices = {str(r["symbol"]).zfill(6): float(r["price"]) for _, r in snapshot.iterrows()
                  if pd.notna(r.get("price"))}
        total = float(cfg["paper"]["initial_capital"])
        top = [r for r in sorted(recs, key=lambda x: x["final_score"], reverse=True)][:n]
        if len(top) < 2:
            return {}
        syms = [r["symbol"] for r in top]
        paper_rows = store.query("SELECT symbol, qty, avg_cost FROM paper_position")
        hold_val = {p["symbol"]: int(p["qty"]) * prices.get(p["symbol"], float(p["avg_cost"]))
                    for p in paper_rows}
        cash = max(0.0, total - sum(hold_val.values()))
        # P（审计 RL-HIGH-1）：w_cur 用实际账户资产归一化——旧实现恒用
        # initial_capital，账户盈亏后权重口径与训练 env（按市值归一）不一致
        actual = cash + sum(hold_val.values())
        if actual <= 0:
            return {}
        w_cur = np.zeros(n + 1, dtype=np.float32)
        w_cur[0] = cash / actual
        for i, s in enumerate(syms):
            w_cur[i + 1] = hold_val.get(s, 0.0) / actual
        sc = np.array([max(0.0, min(1.0, r.get("ml_score") or 0.0)) for r in top],
                      dtype=np.float32)
        chg = [float(r.get("change_pct") or 0.0) for _, r in snapshot.iterrows()
               if pd.notna(r.get("change_pct"))]
        mkt = (np.mean(chg) if chg else 0.0) / 100.0
        cs = float(np.std(chg)) / 100.0 if len(chg) > 1 else 0.0
        mkt_ret20 = mkt_vol20 = None
        if protocol >= 3:
            try:
                from aiq.ml import registry
                ib = store.query(
                    "SELECT trade_date, close FROM daily_bar "
                    "WHERE symbol='000300' AND data_version=? "
                    "ORDER BY trade_date DESC LIMIT 25",
                    (registry.current_data_version(),))
                ib = list(reversed(ib))
                closes = [float(r["close"]) for r in ib if r.get("close")]
                if len(closes) >= 21:
                    mkt_ret20 = float(closes[-1] / closes[-21] - 1.0)
                    mkt_vol20 = float(np.std(np.diff(np.log(np.array(closes)))[-20:]))
            except Exception as e:  # noqa: BLE001
                logger.warning("RL 市场状态观测计算失败（补零）: %s", e)
        obs = build_obs(protocol, n, w_cur, sc, mkt, cs, mkt_ret20, mkt_vol20)
        action, _ = model.predict(obs, deterministic=True)
        from aiq.rl.position_adjust import decode_target_weights
        w_new = decode_target_weights(action, len(syms), float(cfg["rl"]["max_weight"]))
        target_w = {s: float(w_new[i + 1]) for i, s in enumerate(syms)}
        cur_w = {s: float(w_cur[i + 1]) for i, s in enumerate(syms)}
        from aiq.rl.position_adjust import advise
        adjusts = advise(target_w, cur_w, prices, total,
                         adjust_threshold=cfg["rl"]["adjust_threshold"])
        return {a["symbol"]: a["delta_weight"] for a in adjusts}
    except Exception as e:  # noqa: BLE001
        logger.warning("RL 仓位建议失败: %s", e)
        return {}
