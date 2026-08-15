"""高位抛售 walk-forward 真实回测（开 vs 关）——决定是否上线。

复用 replay 管道（prepare_bt_data + predict_walk_forward）→ 同一信号下，
跑两遍 run_backtest：默认（高位抛售关）vs 开启（sell_high_rsi/bias/mom），
对比收益/回撤/夏普/换手。

运行：python research/eval_high_sell.py [--start 2025-08-01] [--end 2026-08-07]
"""
from __future__ import annotations

import argparse
import copy
import logging
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

from aiq.config import load_config  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402
from aiq.ml import registry  # noqa: E402
from aiq.pipeline.bt_data import prepare_bt_data  # noqa: E402
from aiq.pipeline.replay import build_replay_signals, load_llm_cache  # noqa: E402
from aiq.ml.walk_forward import predict_walk_forward  # noqa: E402
from aiq.backtest.engine import run_backtest  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-08-01")
    ap.add_argument("--end", default="2026-08-07")
    args = ap.parse_args()

    cfg = load_config()
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = registry.current_data_version()

    print("准备数据（一次）...")
    prep = prepare_bt_data(store, cfg, args.start, args.end, dv, tag="highsell",
                           prog=lambda *a, **k: None)
    features, index_bars, bars_by_symbol = (prep["features"], prep["index_bars"],
                                            prep["bars_by_symbol"])
    models = store.models_timeline("lgb")
    features, _timeline = predict_walk_forward(models, store, features,
                                               int(cfg["ml"]["label_h"]),
                                               cfg["paths"]["data_dir"],
                                               allow_future_trained=True)
    news_scores, agent_by_date = load_llm_cache(store, args.start, args.end)
    board_map = {s: ("688" if s.startswith(("688", "689"))
                     else "300" if s.startswith(("300", "301", "302")) else "main")
                 for s in features["symbol"]}
    print(f"特征 {len(features)} 行，模型时间线 {len(_timeline)} 段")

    signals = build_replay_signals(cfg, store, features, news_scores,
                                   agent_by_date, None, board_map,
                                   index_bars, bars_by_symbol)
    bench = bars_by_symbol.get(cfg["backtest"].get("benchmark", "000300"))

    # 高位抛售开关组合：关（基线）vs 各开一个 vs 全开
    variants = {
        "关(基线)": {},
        "RSI超买": {"sell_high_rsi": True, "sell_high_rsi_threshold": 75},
        "乖离率>18%": {"sell_high_bias": 0.18},
        "动量衰竭": {"sell_high_mom": True},
        "全开": {"sell_high_rsi": True, "sell_high_rsi_threshold": 75,
                 "sell_high_bias": 0.18, "sell_high_mom": True},
    }

    print(f"\n{'配置':<14}{'总收益':>9}{'年化':>9}{'夏普':>7}{'回撤':>9}{'交易数':>7}{'胜率':>7}")
    print("-" * 62)
    results = {}
    for name, over in variants.items():
        c = copy.deepcopy(cfg)
        c["risk_rules"] = dict(cfg.get("risk_rules", {}))
        c["risk_rules"].update(over)
        res = run_backtest(c, signals, bars_by_symbol, benchmark=bench,
                           top_k=int(c.get("signals", {}).get("top_k_recommend", 5)),
                           run_id=registry.gen_run_id())
        m = res.metrics
        trades = len(res.trades)
        wins = sum(1 for t in res.trades if t.get("pnl") and t["pnl"] > 0)
        wr = wins / trades if trades else 0.0
        results[name] = res
        print(f"{name:<14}{m.get('total_return', 0)*100:>8.1f}%"
              f"{m.get('annual_return', 0)*100:>8.1f}%"
              f"{m.get('sharpe', 0):>7.2f}{m.get('max_drawdown', 0)*100:>8.1f}%"
              f"{trades:>7}{wr*100:>6.0f}%")

    print("\n判定（高位抛售是否值得开）：")
    base = results["关(基线)"].metrics
    base_ret = base.get("total_return", 0)
    for name in ("RSI超买", "乖离率>18%", "动量衰竭", "全开"):
        if name not in results:
            continue
        m = results[name].metrics
        delta = m.get("total_return", 0) - base_ret
        verdict = "✅ 更优" if delta > 0.01 and m.get("sharpe", 0) >= base.get("sharpe", 0) else (
            "❌ 更差" if delta < -0.01 else "≈ 持平")
        print(f"  {name}: 收益差 {delta*100:+.1f}pp，夏普 {m.get('sharpe',0):.2f} vs 基线 {base.get('sharpe',0):.2f} → {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
