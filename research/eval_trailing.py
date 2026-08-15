"""移动止损 A/B：动态止盈（浮盈越厚线越紧）vs 固定比例（backtrader/vnpy 式）。

对照组：
  - 关（无移动止损）
  - 固定 5% / 10% / 15% / 20%（backtrader trailpercent 式）
  - 动态（现状：trailing×收缩因子，默认 10%）

运行：python research/eval_trailing.py [--start 2025-08-01] [--end 2026-08-07]
"""
from __future__ import annotations

import argparse
import copy
import logging
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.CRITICAL)  # 静默 limit_up_pool 断供警告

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
    prep = prepare_bt_data(store, cfg, args.start, args.end, dv, tag="trail",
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

    variants = {
        "无移动止损": {"trailing_stop_pct": 0.0},
        "固定5%": {"trailing_stop_pct": 0.05, "trailing_fixed": True},
        "固定10%": {"trailing_stop_pct": 0.10, "trailing_fixed": True},
        "固定15%": {"trailing_stop_pct": 0.15, "trailing_fixed": True},
        "固定20%": {"trailing_stop_pct": 0.20, "trailing_fixed": True},
        "动态10%(现状)": {"trailing_stop_pct": 0.10},  # 默认动态
    }

    print(f"\n{'配置':<16}{'总收益':>9}{'年化':>9}{'夏普':>7}{'回撤':>9}{'交易数':>7}{'胜率':>7}")
    print("-" * 66)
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
        print(f"{name:<16}{m.get('total_return', 0)*100:>8.1f}%"
              f"{m.get('annual_return', 0)*100:>8.1f}%"
              f"{m.get('sharpe', 0):>7.2f}{m.get('max_drawdown', 0)*100:>8.1f}%"
              f"{trades:>7}{wr*100:>6.0f}%")

    print("\n判定（固定 vs 动态）：")
    dyn = results["动态10%(现状)"].metrics
    no_trail = results["无移动止损"].metrics
    print(f"  动态10% vs 无止损: 收益差 {(dyn['total_return']-no_trail['total_return'])*100:+.1f}pp，"
          f"夏普 {dyn['sharpe']:.2f} vs {no_trail['sharpe']:.2f}")
    for name in ("固定5%", "固定10%", "固定15%", "固定20%"):
        m = results[name].metrics
        delta = m["total_return"] - dyn["total_return"]
        verdict = "✅ 优于动态" if delta > 0.005 and m["sharpe"] >= dyn["sharpe"] else (
            "❌ 劣于动态" if delta < -0.005 else "≈ 持平")
        print(f"  {name} vs 动态10%: 收益差 {delta*100:+.1f}pp，夏普 {m['sharpe']:.2f} → {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
