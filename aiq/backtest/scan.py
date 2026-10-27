"""策略参数扫描（2026-08-12 从 D:/ai-quant-data/scan_strategy.py 搬入 cli）。

复用 replay 数据管道（prepare 一次 + predict 一次）→ 循环参数跑引擎。
评估：总收益/夏普/回撤/换手（夏普优先）。返回结果列表（按夏普降序）。
"""
from __future__ import annotations

import copy
import logging

logger = logging.getLogger(__name__)


def scan_strategy(store, cfg, start="2025-08-01", end="2026-08-07",
                  bull_pfs=(0.08, 0.10), bear_pfs=(0.03, 0.05),
                  weight_powers=(0, 2, 3), passes=2) -> list[dict]:
    """整年 OOS 策略参数扫描：牛熊仓位 × 分数加权幂次。"""
    import numpy as np  # noqa: F401
    from aiq.ml import registry
    from aiq.pipeline.bt_data import prepare_bt_data
    from aiq.pipeline.replay import (build_replay_signals, load_llm_cache,
                                     _holdings_evolve)
    from aiq.ml.walk_forward import predict_walk_forward
    from aiq.backtest.engine import run_backtest as bt_engine

    dv = registry.current_data_version()
    logger.info("扫描数据准备（一次）...")
    prep = prepare_bt_data(store, cfg, start, end, dv, tag="scan_cli",
                           prog=lambda *a, **k: None)
    features, index_bars, bars_by_symbol = (prep["features"], prep["index_bars"],
                                            prep["bars_by_symbol"])
    # 审计 t1 A7（2026-10-27）：基准**代码撞车防护**——与 pipeline/backtest.py 同一
    # 校验（000905/000852 在库内是个股、000300 不在 instrument 表）。config 的
    # benchmark 若命中个股，回测引擎会把个股 K 线当"指数基准"，超额收益全错。
    # resolve_benchmark 命中个股/无行情时 logger.error 并回退 000300（不静默）。
    from aiq.data.index_guard import resolve_benchmark
    _bench_cfg = str(cfg.get("backtest", {}).get("benchmark", "000300"))
    bench_sym, _bench_reason = resolve_benchmark(store, _bench_cfg)
    if _bench_reason:
        logger.error("扫描基准 %s 校验未通过：%s（本次扫描改用 %s）",
                     _bench_cfg, _bench_reason, bench_sym)
    # P0-5（2026-10-22）：含退役模型——走前回放需要历史各代模型，
    # 否则时间线只剩最新模型（用未来模型回放历史 = 前视偏差）。
    models = store.models_timeline("lgb", include_retired=True)
    features, _timeline = predict_walk_forward(models, store, features,
                                               int(cfg["ml"]["label_h"]),
                                               cfg["paths"]["data_dir"],
                                               allow_future_trained=True)
    news_scores, agent_by_date = load_llm_cache(store, start, end)
    board_map = {s: ("688" if s.startswith(("688", "689"))
                     else "300" if s.startswith(("300", "301", "302")) else "main")
                 for s in features["symbol"]}

    results: list[dict] = []
    for bull_pf in bull_pfs:
        for bear_pf in bear_pfs:
            for wp in weight_powers:
                c = copy.deepcopy(cfg)
                c["signals"]["regime"]["bull"]["position_frac"] = bull_pf
                c["signals"]["regime"]["bear"]["position_frac"] = bear_pf
                c["backtest"]["weight_power"] = wp
                signals = build_replay_signals(c, store, features, news_scores,
                                               agent_by_date, None, board_map,
                                               index_bars, bars_by_symbol)
                holdings = None
                for _ in range(max(1, passes)):
                    result = bt_engine(
                        cfg=c, signals=signals, bars_lookup=bars_by_symbol,
                        # 审计 t1 A7：用校验后的 bench_sym（撞码个股已回退 000300）
                        benchmark=bars_by_symbol.get(bench_sym),
                        top_k=int((c.get("signals") or {}).get("top_k_recommend", 5)),
                        run_id=registry.gen_run_id())
                    holdings = _holdings_evolve(result, result.dates)
                m = result.metrics if isinstance(result.metrics, dict) \
                    else result.metrics.__dict__
                # P（审计 D P1-6）：短窗口不出年化/夏普（键缺失）→ 用 0 兜底排序，
                # 并把 effective_days 一并记录（含 warmup 的旧口径不可比）。
                results.append({
                    "bull_pf": bull_pf, "bear_pf": bear_pf, "wp": wp,
                    "ret": m.get("total_return", 0),
                    "sharpe": float(m.get("sharpe") or 0.0),
                    "dd": m.get("max_drawdown", 0), "trades": len(result.trades),
                    "warmup_days": m.get("warmup_days"),
                    "effective_days": m.get("effective_days"),
                    "effective_start": m.get("effective_start")})
                logger.info("牛%s 熊%s wp%s: 收益%+.2f%% 夏普%.2f 回撤%.1f%% %d笔"
                            "（有效窗口 %s 起 %s 日，warmup %s 点）",
                            bull_pf, bear_pf, wp,
                            (m.get("total_return") or 0) * 100,
                            float(m.get("sharpe") or 0.0),
                            (m.get("max_drawdown") or 0) * 100,
                            len(result.trades), m.get("effective_start"),
                            m.get("effective_days"), m.get("warmup_days"))
    results.sort(key=lambda r: -r["sharpe"])
    return results
