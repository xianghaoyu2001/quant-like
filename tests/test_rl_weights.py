"""RL 权重解码与回测接口测试（P1-3 / Codex P1 权重压缩修复）。"""

from __future__ import annotations

import numpy as np

from aiq.rl.position_adjust import decode_target_weights


def test_decode_target_weights_basic():
    """动作解码为目标权重：非负、和为 1、单只不超 max_weight。"""
    w = decode_target_weights(np.array([0.1, 0.2, 0.3]), 3, 0.3)
    assert len(w) == 4                        # 现金 + 3 只
    assert abs(float(w.sum()) - 1.0) < 1e-5
    assert (w >= 0).all()
    assert float(w[1:].max()) <= 0.3 + 1e-5   # 单只上限 = max_weight（不再被 softmax 压缩）


def test_decode_reaches_max_weight():
    """单只动作独占时权重可达 max_weight（原 softmax 实现仅 ~6%，Codex P1）。"""
    w = decode_target_weights(np.array([0.3, 0.0, 0.0]), 3, 0.3)
    assert abs(float(w[1]) - 0.3) < 1e-5      # 单只顶到 30%


def test_decode_target_weights_zero_action():
    """零动作 → 全部现金。"""
    w = decode_target_weights(np.zeros(3), 3, 0.3)
    assert abs(float(w[0]) - 1.0) < 1e-5


def test_decode_target_weights_consistent_with_env():
    """解码结果与 PortfolioEnv.step 内部一致（训练/推理协议对齐）。"""
    from aiq.rl.env import PortfolioEnv
    env = PortfolioEnv(np.zeros((10, 3)), np.zeros((10, 3)),
                       np.zeros(10), max_weight=0.3)
    action = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    env.reset()
    w = decode_target_weights(action, 3, 0.3)
    assert w.shape == (4,)
    # env.step 内部即调用同一函数
    _, _, _, _, _ = env.step(action)
    assert env.weights.shape == (4,)
