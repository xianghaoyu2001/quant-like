"""回测/回放共享的数据准备（P 重写：消除 backtest.py 与 replay.py 两套复制）。

同一份 加载→特征 逻辑供两处调用，保证 benchmark 注入、指数相对收益列、
市场状态列在生产、回测、回放三条路径完全一致（训练/推理列集漂移的根因治理）。
"""

from __future__ import annotations

import logging

import pandas as pd

from aiq.data.industry import load_industry_map
from aiq.features.pipeline import (build_market_state, compute_features_bulk,
                                   load_sentiment_by_date)
from aiq.pipeline.backtest import _load_bars

log = logging.getLogger(__name__)


def prepare_bt_data(store, cfg: dict, start: str, end: str, dv: str, *,
                    tag: str, prog=None, include_benchmark: bool = True,
                    boards: list[str] | None = None) -> dict:
    """加载行情/基本面/指数并生成特征（预热 200 天，特征 MIN_BARS=65）。

    include_benchmark=True 时把 cfg.backtest.benchmark（默认 000300）注入 bars
    白名单——指数不在 instrument 表，不注入则 f_rel_ret_5/20/60 列缺失，
    训练带指数列的模型在预测时 KeyError（audit HIGH bug，原 replay 路径残留）。

    返回 dict: bars_by_symbol / fund_by_symbol / index_bars / features /
    sentiment_by_date / market_state。
    """
    warmup_start = (pd.Timestamp(start) - pd.Timedelta(days=200)).strftime("%Y-%m-%d")
    symbols = [r["symbol"] for r in store.query("SELECT symbol FROM instrument WHERE status='active'")]
    if boards:
        # P1-2（2026-10-25 审查）：分轨回放只加载本轨板块——否则 main 轨回放会给
        # 科创板标的打分（旧实现恒用全市场），还白载 4,000 只数据浪费内存。
        _pref = tuple(str(b) for b in boards)
        symbols = [x for x in symbols if str(x)[:3] in _pref]
        if not symbols:
            raise RuntimeError(f"板块过滤后无标的（boards={list(boards)}）")
    if include_benchmark:
        bench = str(cfg.get("backtest", {}).get("benchmark", "000300"))
        # 000300 固定加入：回测基准与 regime 分段依赖（原基准 000688 是撞码个股）
        symbols = list(dict.fromkeys([*symbols, bench, "000300"]))
    bars_by_symbol = _load_bars(store, symbols, dv, warmup_start, end, min_bars=65)
    if prog:
        prog("数据", 10, f"行情加载完成（{len(bars_by_symbol)} 只，含预热）")
    # P1-11（2026-10-25 审查，已复核·证实）：批量接口 load_fundamentals_many
    # 早已存在却仍逐只发 SQL（5,535 只 → 数千次往返）。改批量。
    fund_by_symbol: dict[str, pd.DataFrame] = {}
    try:
        _fund_rows = store.load_fundamentals_many(list(bars_by_symbol.keys()), dv)
        for sym, rows in _fund_rows.items():
            if rows:
                fund_by_symbol[sym] = pd.DataFrame(rows)
    except Exception as e:  # noqa: BLE001
        log.warning("基本面批量加载失败（退化为无基本面）: %s", e)
    idx_rows = store.load_bars("000300", dv, start=warmup_start, end=end)
    index_bars = None
    if len(idx_rows) >= 100:
        index_bars = pd.DataFrame(idx_rows)
        index_bars["trade_date"] = pd.to_datetime(index_bars["trade_date"])
    valuation_by_symbol: dict[str, pd.DataFrame] = {}
    try:
        # P1-11（2026-10-25 审查，已复核·证实）：**不传 start/end = 全市场全量**
        # （daily_valuation 实测 666 万行）——docstring 自认这是"生产 OOM 的直接原因"。
        # 特征只需要预热起点之后的数据；估值分位类特征按 3 年回看，故再前移 3 年。
        _val_start = (pd.Timestamp(warmup_start)
                      - pd.Timedelta(days=365 * 3)).strftime("%Y-%m-%d")
        val_rows = store.load_valuation_many(
            list(bars_by_symbol.keys()), dv, _val_start, end)
        for sym, rows in val_rows.items():
            if rows:
                valuation_by_symbol[sym] = pd.DataFrame(rows)
    except Exception as e:  # noqa: BLE001
        log.warning("回测估值数据加载失败（估值特征全 NaN）: %s", e)
    sentiment_by_date = load_sentiment_by_date(store)
    market_state = build_market_state(index_bars, bars_by_symbol=bars_by_symbol,
                                      sentiment_by_date=sentiment_by_date)
    # P（2026-08-21 M4 行业动量）：回放/回测与训练同口径（全市场 bars 构建）
    from aiq.features.pipeline import build_industry_momentum
    _ind_map = load_industry_map(store)
    ind_mom = build_industry_momentum(bars_by_symbol, _ind_map)
    # P1-3（2026-10-25 审查，已复核·证实）：**必须接 industry_state**。
    # 旧实现只传了 industry_momentum，没传 industry_state → f_ind_flow_5/20、
    # f_ind_newhigh_60、f_ind_rsi14、f_ind_pb_pct、f_cu_mom_20/60 这 7 个
    # **在役特征**在全部回测/回放/扫描中恒为 NaN，被 predict 用训练均值填充 →
    # 回测口径 ≠ 实盘口径（实盘与训练早已接线）。接线块照抄 train.py:451-472。
    # 注意：三个长表都带时间窗，避免重蹈 P1-11 的全量加载 OOM。
    from aiq.features.pipeline import build_industry_state
    _st_start = (pd.Timestamp(warmup_start)
                 - pd.Timedelta(days=365 * 3)).strftime("%Y-%m-%d")
    try:
        _ff = pd.DataFrame(store.query(
            "SELECT trade_date, symbol, main_net, amount FROM fund_flow_daily "
            "WHERE trade_date>=? AND trade_date<=?", (_st_start, end)))
    except Exception as _e:  # noqa: BLE001
        log.warning("资金流长表加载失败（flow 特征全 NaN）: %s", _e)
        _ff = None
    try:
        _pv = pd.DataFrame(store.query(
            "SELECT trade_date, symbol, pb_mrq FROM daily_valuation "
            "WHERE pb_mrq IS NOT NULL AND trade_date>=? AND trade_date<=? "
            "AND data_version=?",          # ← 双版本共存必须过滤（否则 pivot 重复键崩）
            (_st_start, end, dv)))
    except Exception as _e:  # noqa: BLE001
        log.warning("估值长表加载失败（pb 分位特征全 NaN）: %s", _e)
        _pv = None
    try:
        _cu = pd.DataFrame(store.query(
            "SELECT trade_date, symbol, close FROM commodity_daily "
            "WHERE trade_date<=?", (end,)))
    except Exception as _e:  # noqa: BLE001
        log.warning("商品期货表加载失败（铜动量特征全 NaN）: %s", _e)
        _cu = None
    ind_state = build_industry_state(bars_by_symbol, _ind_map, _ff, _pv, _cu)
    log.info("回测行业状态字典: %d 个交易日", len(ind_state))

    features = compute_features_bulk(bars_by_symbol, fund_by_symbol, tag,
                                     index_bars=index_bars,
                                     industry_map=_ind_map,
                                     sentiment_by_date=sentiment_by_date,
                                     market_state_by_date=market_state,
                                       valuation_by_symbol=valuation_by_symbol,
                                     industry_momentum_by_date=ind_mom,
                                     industry_state_by_date=ind_state,
                                       include_legacy_cs=True)
    if features.empty:
        raise RuntimeError(f"特征表为空，无法{tag}")
    features = features[features["date"].astype(str) >= start]
    if prog:
        prog("特征", 30, f"特征表 {len(features)} 行（预热段已剔除）")
    return {"bars_by_symbol": bars_by_symbol, "fund_by_symbol": fund_by_symbol,
            "index_bars": index_bars, "features": features,
            "sentiment_by_date": sentiment_by_date, "market_state": market_state,
              "valuation_by_symbol": valuation_by_symbol}
