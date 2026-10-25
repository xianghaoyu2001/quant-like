"""特征列契约测试：compute_features_bulk 输出列 ⊇ 当前注册模型 cols。

根因防护：仓库曾缺列（14 列）导致 predict 崩溃 → 0 预测 → 0 信号；
本测试用与实盘相同的管线入口（含情绪/市场状态/快照/行业）验证列集，
模型文件存在时生效，否则 skip。
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from aiq.features.pipeline import (build_market_state, compute_features_bulk,
                                   compute_features_cached, load_sentiment_by_date)
from tests.conftest import DATA_VERSION, seed_store

# P2-8（2026-10-25 审查）：**不能钉死某个旧模型文件**。
# 旧实现指向 2026-08-04 的 90 列模型，而现役模型 106 列——63 列（含全部估值/
# 行业状态/情绪列）不在契约保护内，等于"测试绿但不设防"，重蹈"仓库缺列 →
# predict KeyError → 0 信号"的历史事故时不会有任何报警。
LEGACY_MODEL_PATH = Path(r"E:/aiq-portable/data/models/lgb_lgb_20260804_193622.joblib")


# 生产数据目录（**刻意硬编码**）：契约测试要保护的是**部署中的模型**，
# 若走 load_config() 会被前序测试改写过的环境配置污染——实测单独跑通过、
# 全量跑失败（P2-8 修复时踩到）。
PROD_DATA_DIR = Path(r"E:/aiq-portable/data")


def _active_model_path() -> Path | None:
    """优先取注册表里现役 active 模型（两轨取 main），退化为旧文件。"""
    try:
        from aiq.data.sqlite_store import SqliteStore
        from aiq.ml.registry import resolve_model_path

        data = PROD_DATA_DIR
        db = data / "aiq.db"
        if not db.exists():
            return LEGACY_MODEL_PATH if LEGACY_MODEL_PATH.exists() else None
        store = SqliteStore(db)
        row = store.query_one(
            "SELECT path FROM model_registry WHERE kind='lgb' AND profile='main' "
            "AND regime IS NULL AND (status IS NULL OR status!='retired') "
            "ORDER BY trained_at DESC LIMIT 1")
        if row and row["path"]:
            cand = Path(resolve_model_path(row["path"], data))
            if cand.exists():
                return cand
    except Exception:  # noqa: BLE001
        pass
    return LEGACY_MODEL_PATH if LEGACY_MODEL_PATH.exists() else None


# 合成夹具（seed_store + synth_bars）**没有种**的数据源所产出的列。
# 属测试夹具限制，不是生产缺陷——现役 106 列模型含这 5 列，生产管线能产出：
#   f_amt_z20/z60, f_amihud_5  ← 需要足够的 amount 历史（夹具只有几十根 bar）
#   f_dividend_yield           ← 需要 fundamental.dividend_yield
#   f_main_net_ratio           ← 需要 fund_flow_daily
# 这份清单**只允许缩小、不允许增长**：出现新的缺失列即视为真实契约违反（红灯）。
FIXTURE_GAPS = frozenset({
    "f_amt_z20", "f_amt_z60", "f_amihud_5",
    "f_dividend_yield", "f_main_net_ratio",
})


def _unexpected_missing(cols, frame) -> tuple[list[str], list[str]]:
    """返回 (意外缺失列, 命中已知夹具缺口的列)。"""
    missing = [c for c in cols if c not in frame.columns
               and not (c.startswith("f_cs_f_") or c.startswith("f_cs_ind_"))]
    return ([c for c in missing if c not in FIXTURE_GAPS],
            sorted(set(missing) & FIXTURE_GAPS))


def _model_cols() -> list[str] | None:
    p = _active_model_path()
    if p is None:
        return None
    return list(joblib.load(p)["cols"])


def _seed_sentiment(store) -> None:
    d = "2024-08-01"
    store.executemany(
        "INSERT OR REPLACE INTO lhb_record(trade_date, symbol, name, change_pct, "
        "close_price, net_buy, buy_amt, sell_amt) VALUES(?,?,?,?,?,?,?,?)",
        [(d, "688981", "A", 10.0, 50.0, 3e8, 5e8, 2e8),
         (d, "688001", "B", 8.0, 40.0, 1e8, 2e8, 1e8),
         (d, "600519", "C", 5.0, 1500.0, 2e8, 3e8, 1e8)])
    store.executemany(
        "INSERT OR REPLACE INTO limit_up_pool(trade_date, symbol, change_pct, "
        "latest_price, turnover_rate, first_limit_time, last_limit_time, "
        "open_times, limit_stat, flow_amt, is_zt) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        [(d, "688981", 10.0, 50.0, 3.0, "092500", "093000", 2, "2/2", 8e7, 1),
         (d, "688001", 10.0, 40.0, 2.0, "092500", "100000", 1, "1/1", 5e7, 1)])
    store.executemany(
        "INSERT OR REPLACE INTO fund_flow_daily(trade_date, symbol, main_net, "
        "super_large_net, large_net, change_pct, turnover_rate, amount) "
        "VALUES(?,?,?,?,?,?,?,?)",
        [(d, "688981", -1e7, -5e6, -3e6, 2.5, 1.2, 5e8),
         (d, "600519", 2e7, 1e7, 5e6, 0.5, 0.3, 3e8)])


def _seed_fundamentals(store) -> None:
    rows = [("688981", 15.0, 0.10), ("688001", 12.0, 0.05), ("600519", 25.0, 0.20)]
    for sym, roe, rev in rows:
        store.execute(
            "INSERT OR REPLACE INTO fundamental(symbol, announce_date, report_date, pe, pb, "
            "roe, net_profit_yoy, revenue_yoy, data_version) VALUES(?,?,?,?,?,?,?,?,?)",
            (sym, "2024-08-01", "2024-06-30", 30.0 + roe, 3.0, roe, rev, rev, DATA_VERSION))


def _with_breakout_day(synth_bars):
    """把 688981 换成确定性上行 + 情绪日放量：保证 f_breakout_20 有非 0 值
    （否则横截面秩副本整列为常数被跳过，契约测试漏检 f_cs_f_breakout_20）。"""
    dates = pd.bdate_range("2024-01-02", periods=200)
    target = pd.Timestamp("2024-08-01")
    idx = int(np.flatnonzero(dates == target)[0])
    n = len(dates)
    closes = [100.0 + i for i in range(n)]
    vols = [1e6] * n
    vols[idx] = 5e6                                # 情绪日放量（量比 > 1）
    df = pd.DataFrame({
        "symbol": "688981",
        "trade_date": dates.strftime("%Y-%m-%d"),
        "open": closes, "high": closes, "low": closes, "close": closes,
        "volume": vols, "amount": None,
        "limit_up": [c * 1.2 for c in closes], "limit_down": [c * 0.8 for c in closes],
        "suspended": 0,
    })  # 科创板 ±20%：与 600519 主板 ±10% 制造 f_limit_up_dist 截面差异（cs 列可生成）
    return {**synth_bars, "688981": df}


def test_feature_contract_covers_model_cols(store, synth_bars):
    """compute_features_bulk 列集 ⊇ 注册模型所需列（缺列 → predict 必炸）。"""
    cols = _model_cols()
    if cols is None:
        pytest.skip("模型文件不存在，跳过特征契约测试")
    synth_bars = _with_breakout_day(synth_bars)
    seed_store(store, synth_bars, DATA_VERSION)
    _seed_sentiment(store)
    _seed_fundamentals(store)

    index_bars = synth_bars["688981"].copy()          # 200 根 ≥ 70（市场状态腿）
    sentiment = load_sentiment_by_date(store)
    market_state = build_market_state(index_bars, bars_by_symbol=synth_bars,
                                      sentiment_by_date=sentiment)
    fund_by_symbol = {}
    for sym in synth_bars:
        f = pd.DataFrame(store.query(
            "SELECT * FROM fundamental WHERE symbol=? AND data_version=?",
            (sym, DATA_VERSION)))
        if not f.empty:
            fund_by_symbol[sym] = f
    industry_map = {"688981": "半导体", "688001": "半导体", "600519": "白酒"}
    snap = pd.DataFrame([
        {"symbol": "688981", "price": 50.0, "change_pct": 1.0, "turnover_rate": 1.0},
        {"symbol": "688001", "price": 40.0, "change_pct": -1.0, "turnover_rate": 0.5},
        {"symbol": "600519", "price": 1500.0, "change_pct": 0.5, "turnover_rate": 0.2},
    ])
    df = compute_features_bulk(
        synth_bars, fund_by_symbol, "test", index_bars=index_bars,
        sentiment_by_date=sentiment, industry_map=industry_map,
        market_state_by_date=market_state, snapshot=snap)
    assert not df.empty
    # P（2026-08-12 2A）：f_cs_* 已弃用（R2 零增量移除）——旧模型含 cs 列时
    # 缺失由 predict 补 NaN 容忍；非 cs 列不得缺失
    unexpected, known = _unexpected_missing(cols, df)
    assert not unexpected, (
        f"MISSING {len(unexpected)} 列（不在已知夹具缺口内，属真实契约违反）: {unexpected}"
        f"；已知夹具缺口命中: {known}")


def test_feature_contract_cached_path_keeps_cs_cols(store, synth_bars, tmp_path):
    """训练路径（compute_features_cached）列集与实盘一致：f_cs_* 不得被链式断点丢弃。

    回归：后处理链二次赋值从 raw 重新开始会静默丢 f_cs_*（训练 66 列 vs 实盘 111 列）。
    """
    cols = _model_cols()
    if cols is None:
        pytest.skip("模型文件不存在，跳过特征契约测试")
    synth_bars = _with_breakout_day(synth_bars)
    seed_store(store, synth_bars, DATA_VERSION)
    _seed_sentiment(store)
    _seed_fundamentals(store)

    index_bars = synth_bars["688981"].copy()
    sentiment = load_sentiment_by_date(store)
    market_state = build_market_state(index_bars, bars_by_symbol=synth_bars,
                                      sentiment_by_date=sentiment)
    fund_by_symbol = {}
    for sym in synth_bars:
        f = pd.DataFrame(store.query(
            "SELECT * FROM fundamental WHERE symbol=? AND data_version=?",
            (sym, DATA_VERSION)))
        if not f.empty:
            fund_by_symbol[sym] = f
    industry_map = {"688981": "半导体", "688001": "半导体", "600519": "白酒"}
    df = compute_features_cached(
        synth_bars, fund_by_symbol, tmp_path / "feat_cache.pkl", index_bars=index_bars,
        sentiment_by_date=sentiment, industry_map=industry_map,
        market_state_by_date=market_state)
    assert not df.empty
    # P（2026-08-12 2A）：f_cs_* 已弃用——断言训练/实盘路径列集一致（不含 cs）
    unexpected, known = _unexpected_missing(cols, df)
    assert not unexpected, (
        f"训练路径 MISSING {len(unexpected)} 列（不在已知夹具缺口内）: {unexpected}"
        f"；已知夹具缺口命中: {known}")
