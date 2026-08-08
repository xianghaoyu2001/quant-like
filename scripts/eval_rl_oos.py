"""RL 权重回测验证（P1-3）：walk-forward 对比 RL 组合 vs 等权 top-k vs 基准。

运行：python scripts/eval_rl_oos.py [--top-n 20] [--timesteps 30000] [--test-ratio 0.3]
输出：测试窗内两组合的净值指标对比（总收益/年化/夏普/回撤/交易数）。
结论供人工判断：RL 建议不显著劣于等权 top-k 才保留（否则应关闭 rl.enabled）。
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from aiq.config import load_config  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402
from aiq.ml import registry  # noqa: E402
from scripts.train_rl import load_scored_pool  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--timesteps", type=int, default=30_000)
    parser.add_argument("--test-ratio", type=float, default=0.3)
    args = parser.parse_args()

    cfg = load_config()
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    pool = load_scored_pool(store, cfg)
    if pool is None:
        print("无可用数据/模型，退出")
        return 1
    dates, returns, scores, market = (pool["dates"], pool["returns"],
                                      pool["scores"], pool["market"])
    split = max(20, int(len(dates) * (1 - args.test_ratio)))
    test_dates = dates[split:]
    if len(test_dates) < 20:
        print("测试窗过短（<20 日），退出")
        return 1

    # 1. 训练窗内训练 PPO
    from aiq.rl.env import PortfolioEnv
    from aiq.rl.position_adjust import decode_target_weights
    from stable_baselines3 import PPO
    env = PortfolioEnv(returns=returns[:split], scores=scores[:split],
                       market=market[:split], max_weight=cfg["rl"]["max_weight"],
                       lambda_drawdown=cfg["rl"]["lambda_drawdown"],
                       lambda_turnover=cfg["rl"]["lambda_turnover"],
                       fee_rate=cfg["rl"].get("fee_rate", 0.0013),
                       seed=cfg["rl"]["seed"])
    model = PPO("MlpPolicy", env, verbose=0, seed=cfg["rl"]["seed"], n_steps=256)
    model.learn(total_timesteps=args.timesteps)

    # 2. 测试窗：RL 目标权重 provider（obs 与推理侧 _rl_advise 协议一致）
    n, max_w = args.top_n, float(cfg["rl"]["max_weight"])
    closes, score_by_date = pool["closes"], pool["score_by_date"]
    market_by_date = pool["market_by_date"]
    # P（2026-08-07 HuntSignals）：协议从本窗训练模型的 obs 维度反推（原实现
    # 拼 2n+3 维对 2n+5 模型 predict 形状报错）；mkt_ret20/vol20 与训练一致
    # 传 None（build_obs 落 0.0，env 训练同样全零）
    _obs_dim = int(model.observation_space.shape[0])
    protocol = 3 if _obs_dim == 2 * n + 5 else (2 if _obs_dim == 2 * n + 3 else 1)

    def rl_provider(date: str, broker):
        ranked = sorted(score_by_date.get(date, {}).items(),
                        key=lambda kv: kv[1], reverse=True)[:n]
        if len(ranked) < 2:
            return {}
        syms = [s for s, _ in ranked]
        raw = np.array([sc for _, sc in ranked], dtype=np.float32)
        order = raw.argsort().argsort()
        sc = order / max(len(order) - 1, 1)
        prices = {s: closes.get(s, {}).get(date) for s in syms}
        hold_val = {s: int(p.qty) * (prices.get(s) or p.avg_cost)
                    for s, p in broker.positions.items() if s in syms}
        total = broker.total_asset({s: prices[s] for s in prices if prices[s]})
        w_cur = np.zeros(n + 1, dtype=np.float32)
        if total > 0:
            w_cur[0] = max(0.0, total - sum(hold_val.values())) / total
            for i, s in enumerate(syms):
                w_cur[i + 1] = hold_val.get(s, 0.0) / total
        else:
            w_cur[0] = 1.0
        # P（2026-08-07 HuntSignals）：改用 inference.build_obs 单点构造——
        # 原内联只拼 2n+3 维（缺协议 3 的 mkt_ret20/mkt_vol20），对 2n+5 模型
        # predict 形状报错；且市场动量/波动需与推理同源（000300）
        from aiq.rl.inference import build_obs as _build_obs
        cs = float(np.std([sc_ for _, sc_ in ranked])) if len(ranked) > 1 else 0.0
        obs = _build_obs(protocol, n, w_cur, sc, market_by_date.get(date, 0.0), cs)
        action, _ = model.predict(obs, deterministic=True)
        w = decode_target_weights(action, n, max_w)
        return {s: float(w[i + 1]) for i, s in enumerate(syms)}

    # 3. 回测对比（同一 signals/bar 数据）
    from aiq.backtest.engine import run_backtest
    bt_cfg = cfg["backtest"]
    signals = {d: [] for d in test_dates}
    bars = pool["bars_by_symbol"]
    idx_rows = store.load_bars(cfg["backtest"].get("benchmark", "000688"),
                               registry.current_data_version())
    bench = pd.DataFrame(idx_rows) if len(idx_rows) else None
    res_rl = run_backtest(bt_cfg, signals, bars, benchmark=bench, top_k=n,
                          target_provider=rl_provider)
    res_eq = run_backtest(bt_cfg, signals, bars, benchmark=bench, top_k=n)

    # 4. 输出对比
    def row(name: str, res) -> None:
        m = res.metrics
        print(f"{name:<10} 总收益 {m.get('total_return', 0):>8.2%} "
              f"年化 {m.get('annual_return', 0):>8.2%} "
              f"夏普 {m.get('sharpe', 0):>6.2f} "
              f"回撤 {m.get('max_drawdown', 0):>8.2%} "
              f"交易 {m.get('n_trades', 0):>5d}")

    print(f"测试窗 {test_dates[0]} ~ {test_dates[-1]}（{len(test_dates)} 日）")
    row("RL", res_rl)
    row("等权top-k", res_eq)
    if res_rl.metrics.get("total_return", 0) < res_eq.metrics.get("total_return", 0) - 0.05:
        print("提示：RL 组合显著劣于等权 top-k，建议关闭 rl.enabled 或继续调参")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
