"""用库内数据训练 RL 仓位模型（PPO）。

流程：全市场历史收益/评分 → 每日动态 top-N 候选池 → PortfolioEnv → PPO 训练。
运行：python scripts/train_rl.py [--top-n 20] [--timesteps 60000]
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


def load_scored_pool(store: SqliteStore, cfg: dict,
                     oos_start: str | None = None,
                     top_n: int = 20) -> dict | None:
    """全市场特征 + 模型打分 → 逐日动态候选池数据（训练/回测共用，P1-1/P1-3）。

    返回 {dates, returns, scores, market, market_by_date, score_by_date, closes,
    bars_by_symbol}；数据/模型缺失返回 None。oos_start 时只保留该日及以后的评分。
    """
    dv = registry.current_data_version()
    symbols = [r["symbol"] for r in store.query(
        "SELECT symbol FROM daily_bar WHERE data_version=? "
        "GROUP BY symbol HAVING COUNT(*)>800", (dv,))]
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
    feat = feat.copy()
    feat["score"] = pred.values if hasattr(pred, "values") else pred
    if oos_start:
        feat = feat[feat["date"] >= oos_start]
    if len(feat) < 50:
        print("评分样本不足（OOS 窗口过短），跳过")
        return None

    dates = sorted(feat["date"].unique())
    score_by_date: dict[str, dict[str, float]] = {}
    for _, r in feat.iterrows():
        score_by_date.setdefault(r["date"], {})[r["symbol"]] = float(r["score"])
    closes = {s: dict(zip(df["trade_date"], df["close"]))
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

    P1-1：训练池 = 逐日按评分取 top-n（与推理侧动态候选池一致），
         修复"固定 20 只 vs 每日动态池"的分布漂移。
    P1-2：传 oos_start（模型 train_end_date+缓冲）时只用模型未见过的日期评分。
    features/bars_by_symbol：主训练流程已算好的特征表与日线（避免重复全市场
    特征计算）；缺省时回退到 load_scored_pool 自行计算。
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
    """从主训练流程传入的特征表/日线直接构建 RL 训练池（不重复算特征）。

    与 load_scored_pool 的评分/池化逻辑一致：模型打分 → 逐日 top-n 候选池。
    """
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
    score_by_date: dict[str, dict[str, float]] = {}
    for _, r in feat.iterrows():
        score_by_date.setdefault(r["date"], {})[r["symbol"]] = float(r["score"])
    closes = {s: dict(zip(df["trade_date"], df["close"]))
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
