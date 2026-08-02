"""离线回测：历史特征 → 模型打分 → 事件驱动回测 → 落库。"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from aiq.common.timezone import now
from aiq.common.task_lock import exclusive
from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore
from aiq.features.pipeline import compute_features_bulk
from aiq.ml import lgb_model, registry
from aiq.ml.labels import make_labels

logger = logging.getLogger(__name__)


def _load_bars(store: SqliteStore, symbols: list[str], dv: str,
               start: str, end: str, min_bars: int = 100) -> dict[str, pd.DataFrame]:
    """批量加载日线。min_bars：窗口内最少 bar 数（特征 MIN_BARS=65；
    短窗口回测用 65，训练用 100）。"""
    out = {}
    for sym in symbols:
        rows = store.load_bars(sym, dv, start=start, end=end)
        if len(rows) < min_bars:
            continue
        df = pd.DataFrame(rows)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        out[sym] = df
    return out


def run_offline_backtest(cfg: dict | None = None, model_path: str | None = None,
                         start: str | None = None, end: str | None = None,
                         top_k: int = 5, min_score: float | None = None):
    return _run_offline_backtest_impl(cfg, model_path, start, end, top_k, min_score)


@exclusive("backtest")
def _run_offline_backtest_impl(cfg, model_path, start, end, top_k, min_score):
    from aiq.backtest.engine import run_backtest as bt_engine

    from aiq.pipeline.progress import write_progress as _wp
    cfg = cfg or load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = registry.current_data_version()
    end = end or now().strftime("%Y-%m-%d")
    start = start or (pd.Timestamp(end) - pd.Timedelta(days=365 * 2 + 30)).strftime("%Y-%m-%d")

    def prog(phase: str, pct: int, msg: str, status: str = "running", error: str | None = None):
        _wp(cfg, "backtest", phase, pct, msg, status=status, error=error)

    prog("准备", 5, f"回测窗口 {start} ~ {end}")
    # 预热窗口：特征需 65 根 bar 预热（technical.MIN_BARS），往前多拉 200 天
    warmup_start = (pd.Timestamp(start) - pd.Timedelta(days=200)).strftime("%Y-%m-%d")
    symbols = [r["symbol"] for r in store.query("SELECT symbol FROM instrument WHERE status='active'")]
    bars_by_symbol = _load_bars(store, symbols, dv, warmup_start, end, min_bars=65)
    prog("数据", 10, f"行情加载完成（{len(bars_by_symbol)} 只，含预热）")
    fund_by_symbol = {}
    for sym in bars_by_symbol:
        f = pd.DataFrame(store.query("SELECT * FROM fundamental WHERE symbol=? AND data_version=?", (sym, dv)))
        if not f.empty:
            fund_by_symbol[sym] = f

    # 必须传 index_bars（沪深300）：否则 f_rel_ret_5/20/60 列不生成，
    # 而模型是用带 index_bars 的训练数据训练的，predict 时会 KeyError（audit HIGH bug）
    idx_rows = store.load_bars("000300", dv, start=warmup_start, end=end)
    index_bars = None
    if len(idx_rows) >= 100:
        index_bars = pd.DataFrame(idx_rows)
        index_bars["trade_date"] = pd.to_datetime(index_bars["trade_date"])
    from aiq.data.industry import load_industry_map
    from aiq.features.pipeline import _load_sentiment_by_date
    features = compute_features_bulk(bars_by_symbol, fund_by_symbol, "bt",
                                     index_bars=index_bars,
                                     industry_map=load_industry_map(store),
                                     sentiment_by_date=_load_sentiment_by_date(store))
    if features.empty:
        raise RuntimeError("特征表为空，无法回测")
    # 信号只取回测窗口内（预热段不产生信号）
    features = features[features["date"].astype(str) >= start]
    prog("特征", 30, f"特征表 {len(features)} 行（预热段已剔除）")

    labeled = make_labels(features, bars_by_symbol, cfg["ml"]["label_h"], cfg["ml"]["label_threshold"])
    prog("标签", 40, f"标签生成 {len(labeled)} 行")

    walk_forward = bool(cfg.get("backtest", {}).get("walk_forward", True))
    timeline: list[dict] = []
    if walk_forward and model_path is None:
        # P0-1 走前回放：每个决策日用当时已训练完成的模型（防样本内偏差）
        models = store.models_timeline("lgb")
        if not models:
            raise RuntimeError("无可用模型，请先训练")
        from aiq.ml.walk_forward import predict_walk_forward
        features, timeline = predict_walk_forward(
            models, store, features, int(cfg["ml"]["label_h"]),
            cfg["paths"]["data_dir"])
        prog("预测", 50, f"Walk-forward 预测完成（{len(timeline)} 段模型时间线）")
    else:
        if model_path is None:
            m = store.latest_model("lgb")
            if not m:
                raise RuntimeError("无可用模型，请先训练")
            model_path = registry.resolve_model_path(m["path"], cfg["paths"]["data_dir"])
        scores = lgb_model.predict(model_path, features)
        features = features.copy()
        features["score"] = scores
        prog("预测", 50, "模型预测完成（单模型模式）")

    # signals: date -> [(symbol, score)]（向量化分组，P3-8）
    signals: dict[str, list[tuple[str, float]]] = {}
    for d, g in features.groupby("date", sort=True):
        signals[str(d)] = list(zip(g["symbol"], g["score"].astype(float)))

    bt_cfg = cfg["backtest"]
    prog("回测", 70, "回测引擎撮合中（逐日回放）")
    result = bt_engine(cfg=bt_cfg, signals=signals, bars_lookup=bars_by_symbol,
                       benchmark=bars_by_symbol.get(cfg["backtest"]["benchmark"]),
                       top_k=top_k, min_score=min_score, run_id=registry.gen_run_id())
    prog("落库", 90, "回测结果落库")

    run_id = result.run_id
    curve = {"dates": [str(d) for d in result.dates],
             "equity": [float(v) for v in result.equity_curve],
             "bench": [float(v) for v in (result.benchmark_curve or [])]}
    meta = {"walk_forward": walk_forward, "timeline": timeline}
    store.insert_backtest_run({
        "run_id": run_id, "config_json": json.dumps(cfg, ensure_ascii=False),
        "data_version": dv, "feature_version": "bt",
        "model_version": json.dumps(meta, ensure_ascii=False),
        "start": start, "end": end, "metrics_json": json.dumps(result.metrics, ensure_ascii=False),
        "curve_json": json.dumps(curve, ensure_ascii=False),
        "status": "done"})
    store.insert_backtest_trades(run_id, result.trades)
    prog("完成", 100, f"回测完成：{len(result.trades)} 笔成交", status="done")
    return result
