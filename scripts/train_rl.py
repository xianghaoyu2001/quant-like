"""用库内数据训练 RL 仓位模型（PPO）。

流程：全市场历史收益/评分 → 每日动态 top-N 候选池 → PortfolioEnv → PPO 训练。
运行：python scripts/train_rl.py [--top-n 20] [--timesteps 60000]

2026-08-13 恢复归档：补上历史缺失的 _mkt_series 函数（此前被引用但从未定义，
调用即 NameError——RL 训练链路在归档前就是断的）。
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


def _mkt_series(index_bars: pd.DataFrame | None,
                dates: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """市场 20 日动量/波动序列（协议 3 观测；与推理侧 build_obs 的 mkt_ret20/mkt_vol20 同源）。

    dates: 决策日列表（str，YYYY-MM-DD）。返回 (mkt_ret20, mkt_vol20)，
    各为 (len(dates),) float32 数组——对应每个决策日的 000300 as-of 20 日动量
    （close/close_20 - 1）与 20 日对数收益波动。index_bars 为空或日期缺失时补 0。
    """
    n = len(dates)
    zero = np.zeros(n, dtype=np.float32)
    if index_bars is None or index_bars.empty or "close" not in index_bars.columns:
        return zero, zero
    ib = index_bars.copy()
    ib["trade_date"] = pd.to_datetime(ib["trade_date"]).dt.strftime("%Y-%m-%d")
    ib = ib.sort_values("trade_date").reset_index(drop=True)
    close = ib["close"].astype(float)
    ret20 = close.pct_change(20)
    logret = np.log(close / close.shift(1))
    vol20 = logret.rolling(20).std()
    dmap = {d: i for i, d in enumerate(ib["trade_date"])}
    ret20_arr = np.zeros(n, dtype=np.float32)
    vol20_arr = np.zeros(n, dtype=np.float32)
    for i, d in enumerate(dates):
        pos = dmap.get(str(d)[:10])
        if pos is None:
            continue
        r = ret20.iloc[pos]
        v = vol20.iloc[pos]
        if not np.isnan(r):
            ret20_arr[i] = float(r)
        if not np.isnan(v):
            vol20_arr[i] = float(v)
    return ret20_arr, vol20_arr


def load_scored_pool(store: SqliteStore, cfg: dict,
                     oos_start: str | None = None,
                     top_n: int = 20,
                     _max_symbols: int = 0) -> dict | None:
    """全市场特征 + 模型打分 → 逐日动态候选池数据（训练/回测共用，P1-1/P1-3）。

    返回 {dates, returns, scores, market, market_by_date, score_by_date, closes,
    bars_by_symbol}；数据/模型缺失返回 None。oos_start 时只保留该日及以后的评分。
    _max_symbols: 子样本股票数（0=全部；16GB 内存验证用 300~500 控制峰值）。
    """
    dv = registry.current_data_version()
    symbols = [r["symbol"] for r in store.query(
        "SELECT symbol FROM daily_bar WHERE data_version=? "
        "GROUP BY symbol HAVING COUNT(*)>800", (dv,))]
    if _max_symbols > 0:
        symbols = symbols[:_max_symbols]
        print(f"[子样本] 限 {_max_symbols} 只（全市场 {len(symbols)}）")
    if len(symbols) < 5:
        print("候选池不足，跳过")
        return None
    m = store.latest_model("lgb")
    if not m:
        print("无可用模型，跳过")
        return None
    model_path = registry.resolve_model_path(m["path"], cfg["paths"]["data_dir"])

    bars_map = store.load_bars_many(symbols, dv)
    bars_by_symbol = {s: pd.DataFrame(rows) for s, rows in bars_map.items()
                      if len(rows) > 800}
    if len(bars_by_symbol) < 5:
        print("有历史日线的股票不足，跳过")
        return None
    fund_by_symbol: dict[str, pd.DataFrame] = {}
    for sym in bars_by_symbol:
        f = pd.DataFrame(store.query(
            "SELECT * FROM fundamental WHERE symbol=? AND data_version=?", (sym, dv)))
        if not f.empty:
            fund_by_symbol[sym] = f
    index_rows = store.load_bars("000300", dv)
    index_bars = pd.DataFrame(index_rows) if len(index_rows) >= 100 else None
    if index_bars is not None:
        index_bars["trade_date"] = pd.to_datetime(index_bars["trade_date"])

    from aiq.features.pipeline import load_sentiment_by_date, compute_features_bulk
    from aiq.ml.lgb_model import predict as lgb_predict
    from aiq.data.industry import load_industry_map
    feat = compute_features_bulk(bars_by_symbol, fund_by_symbol, "rl",
                                 index_bars=index_bars,
                                 industry_map=load_industry_map(store),
                                 sentiment_by_date=load_sentiment_by_date(store))
    if feat.empty:
        print("特征为空，跳过")
        return None
    pred = lgb_predict(model_path, feat)
    feat["score"] = pred.values if hasattr(pred, "values") else pred
    if oos_start:
        feat = feat[feat["date"] >= oos_start]
    if len(feat) < 50:
        print("评分样本不足（OOS 窗口过短），跳过")
        return None

    dates = sorted(feat["date"].unique())
    # P（2026-08-13 OOM 修复）：iterrows 对 546 万行逐行迭代会触发整表 float64
    # 转换（MemoryError 实证）；改用列子集 + groupby 向量化构建 score_by_date，
    # 内存峰值从整表多份降到仅 3 列。
    score_by_date: dict[str, dict[str, float]] = {}
    _sub = feat[["date", "symbol", "score"]].dropna(subset=["score"])
    for _d, _g in _sub.groupby("date", sort=False):
        score_by_date[str(_d)] = dict(zip(_g["symbol"].astype(str),
                                          _g["score"].astype(float)))
    del _sub, feat
    import gc as _gc
    _gc.collect()
    closes = {s: dict(zip(df["trade_date"].astype(str).str[:10], df["close"]))
              for s, df in bars_by_symbol.items()}
    returns, scores, market = _build_daily_pool(score_by_date, dates, closes, top_n)
    if returns.shape[0] < 10:
        print("动态候选池天数不足，跳过")
        return None
    return {
        "dates": dates, "returns": returns, "scores": scores, "market": market,
        "market_by_date": dict(zip(dates[:-1], market.tolist())),
        "score_by_date": score_by_date, "closes": closes,
        "bars_by_symbol": bars_by_symbol,
        "index_bars": index_bars,
    }


def train_rl_from_store(cfg: dict, store: SqliteStore,
                        top_n: int = 20, timesteps: int = 300_000,
                        oos_start: str | None = None,
                        features: pd.DataFrame | None = None,
                        bars_by_symbol: dict[str, pd.DataFrame] | None = None,
                        index_bars: pd.DataFrame | None = None) -> str | None:
    """用库内数据训练 PPO 仓位模型，返回模型路径（失败返回 None）。

    供 scripts/train_rl.py CLI 与 aiq.pipeline.train.run_training 共用，
    使调度器每周日重训 LightGBM 时顺带更新 RL 模型（否则 RL 永不自动更新）。
    """
    if features is not None and bars_by_symbol is not None:
        pool = _pool_from_features(store, cfg, features, bars_by_symbol,
                                   top_n=top_n, oos_start=oos_start)
    else:
        pool = load_scored_pool(store, cfg, oos_start=oos_start, top_n=top_n)
    if pool is None:
        return None
    returns, scores, market = pool["returns"], pool["scores"], pool["market"]
    top_n = min(top_n, returns.shape[1])

    # 协议 3 观测：市场 20 日动量/波动（000300，与推理同源；HuntSignals 修复）
    ib = index_bars if index_bars is not None else pool.get("index_bars")
    mkt_ret20, mkt_vol20 = _mkt_series(ib, pool["dates"])

    from aiq.rl.train import train
    version = registry.gen_version("ppo")
    model_dir = pathlib.Path(cfg["paths"]["data_dir"]) / "models"
    path = train(returns, scores, market, cfg, model_dir, version, timesteps=timesteps,
                 mkt_ret20=mkt_ret20, mkt_vol20=mkt_vol20)
    print(f"RL 模型已保存: {model_dir}/ppo_{version}.zip")
    return path


def _pool_from_features(store: SqliteStore, cfg: dict,
                        features: pd.DataFrame,
                        bars_by_symbol: dict[str, pd.DataFrame],
                        top_n: int = 20,
                        oos_start: str | None = None) -> dict | None:
    """从主训练流程传入的特征表/日线直接构建 RL 训练池（不重复算特征）。"""
    m = store.latest_model("lgb")
    if not m:
        print("无可用模型，跳过")
        return None
    model_path = registry.resolve_model_path(m["path"], cfg["paths"]["data_dir"])
    if features.empty:
        print("特征为空，跳过")
        return None
    from aiq.ml.lgb_model import predict as lgb_predict
    feat = features.copy()
    pred = lgb_predict(model_path, feat)
    feat["score"] = pred.values if hasattr(pred, "values") else pred
    if oos_start:
        feat = feat[feat["date"] >= oos_start]
    if len(feat) < 50:
        print("评分样本不足（OOS 窗口过短），跳过")
        return None

    dates = sorted(feat["date"].unique())
    # P（2026-08-13 OOM 修复）：同 load_scored_pool——groupby 向量化替代 iterrows
    score_by_date: dict[str, dict[str, float]] = {}
    _sub = feat[["date", "symbol", "score"]].dropna(subset=["score"])
    for _d, _g in _sub.groupby("date", sort=False):
        score_by_date[str(_d)] = dict(zip(_g["symbol"].astype(str),
                                          _g["score"].astype(float)))
    del _sub, feat
    import gc as _gc
    _gc.collect()
    closes = {s: dict(zip(df["trade_date"].astype(str).str[:10], df["close"]))
              for s, df in bars_by_symbol.items()}
    returns, scores, market = _build_daily_pool(score_by_date, dates, closes, top_n)
    if returns.shape[0] < 10:
        print("动态候选池天数不足，跳过")
        return None
    return {
        "dates": dates, "returns": returns, "scores": scores, "market": market,
        "market_by_date": dict(zip(dates[:-1], market.tolist())),
        "score_by_date": score_by_date, "closes": closes,
        "bars_by_symbol": bars_by_symbol,
        "index_bars": None,
    }


def _build_daily_pool(score_by_date: dict[str, dict[str, float]],
                      dates: list[str], closes: dict[str, dict[str, float]],
                      top_n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """逐日取评分前 top_n 构成候选池，返回 (returns, scores, market)。

    returns[j, i] = log(close_{d_{j+1}} / close_{d_j})；评分按日横截面
    百分位归一化到 [0,1]（与推理侧 rank_normalize 一致，P1-1）。
    """
    n = top_n
    returns = np.zeros((len(dates) - 1, n), dtype=np.float32)
    scores = np.zeros((len(dates) - 1, n), dtype=np.float32)
    for j in range(len(dates) - 1):
        d, nxt = dates[j], dates[j + 1]
        ranked = sorted(score_by_date[d].items(),
                        key=lambda kv: kv[1], reverse=True)[:n]
        for i, (sym, sc) in enumerate(ranked):
            scores[j, i] = sc
            c0 = closes.get(sym, {}).get(d)
            c1 = closes.get(sym, {}).get(nxt)
            if c0 and c1 and c0 > 0 and c1 > 0:
                returns[j, i] = float(np.log(c1 / c0))
    for j in range(scores.shape[0]):
        row = scores[j]
        order = row.argsort().argsort()
        scores[j] = order / max(len(row) - 1, 1)
    return returns, scores, returns.mean(axis=1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--timesteps", type=int, default=300_000)
    args = parser.parse_args()

    cfg = load_config()
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    path = train_rl_from_store(cfg, store, top_n=args.top_n, timesteps=args.timesteps)
    return 0 if path else 1


if __name__ == "__main__":
    raise SystemExit(main())
