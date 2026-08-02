"""冒烟测试：全模块导入 + 合成数据训练/回测闭环（不联网）。

运行：D:\\ai-quant-data\\venv\\Scripts\\python.exe scripts/smoke_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd


def main() -> int:
    print("1) 全模块导入...")
    import aiq
    from aiq.backtest import broker, engine, metrics
    from aiq.data import akshare_client, incremental, point_in_time, provider, sqlite_store, universe
    from aiq.features import fundamental, pipeline, technical
    from aiq.llm import agents_bridge, agents_local, deepseek_client, sentiment
    from aiq.ml import cv, labels, lgb_model, registry
    from aiq.notify import weixin_channel
    from aiq.paper import account, live
    from aiq.pipeline import backtest, cycle, train
    from aiq.rl import env, position_adjust, train as rl_train
    from aiq.scheduler import jobs
    from aiq.signals import aggregator
    print("   全部导入成功")

    print("2) 合成数据训练/预测闭环...")
    import tempfile
    tmp = tempfile.mkdtemp()
    store = sqlite_store.SqliteStore(Path(tmp) / "t.db")
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2023-01-02", periods=400)
    bars_by_symbol = {}
    for sym in ["688981", "688001", "688002", "600519", "000001"]:
        price = 100 * np.cumprod(1 + rng.normal(0.0005, 0.02, len(dates)))
        df = pd.DataFrame({"symbol": sym,
                           "trade_date": [d.strftime("%Y-%m-%d") for d in dates],
                           "open": price * 0.999, "high": price * 1.01, "low": price * 0.99,
                           "close": price, "volume": rng.uniform(1e6, 5e6, len(dates)),
                           "amount": None, "limit_up": price * 1.1, "limit_down": price * 0.9,
                           "suspended": 0})
        store.upsert_bars(df.to_dict("records"), "v1")
        bars_by_symbol[sym] = df.copy()
    for df in bars_by_symbol.values():
        df["trade_date"] = pd.to_datetime(df["trade_date"])

    features = pipeline.compute_features_bulk(bars_by_symbol, {}, "smoke")
    labeled = labels.make_labels(features, bars_by_symbol, 5, 0.03)
    labeled = labeled[labeled["ret_fwd"].notna()].reset_index(drop=True)
    dates_u = sorted(labeled["date"].unique())
    cut = int(len(dates_u) * 0.8)
    train_df = labeled[labeled["date"].isin(set(dates_u[:cut]))]
    valid_df = labeled[labeled["date"].isin(set(dates_u[cut:]))]
    params = {"n_estimators": 120, "learning_rate": 0.05, "num_leaves": 15,
              "min_child_samples": 10, "early_stopping_rounds": 30, "seed": 42}
    art = lgb_model.train(train_df, valid_df, params, "smoke_v1", Path(tmp))
    scores = lgb_model.predict(art.path, valid_df)
    print(f"   训练完成 MAE={art.metrics['mae']:.4f} AUC={art.metrics.get('auc_y_buy')}")
    print(f"   预测分数样例: {scores.head(3).round(4).tolist()}")

    print("3) 回测闭环...")
    signals = {}
    for d in sorted(valid_df["date"].unique()):
        sub = valid_df[valid_df["date"] == d].copy()
        sub["score"] = lgb_model.predict(art.path, sub)
        signals[d] = [(r.symbol, float(r.score)) for r in sub.itertuples()]
    result = engine.run_backtest(cfg={"initial_capital": 1e6, "commission_rate": 0.00025,
                                      "min_commission": 5.0, "stamp_tax_rate": 0.0005,
                                      "transfer_fee_rate": 0.00001, "slippage": 0.001},
                                 signals=signals, bars_lookup=bars_by_symbol, top_k=3)
    print(f"   回测完成: 总收益 {result.metrics.get('total_return'):.2%} "
          f"夏普 {result.metrics.get('sharpe'):.2f} 最大回撤 {result.metrics.get('max_drawdown'):.2%} "
          f"交易 {result.metrics.get('n_trades')} 笔")

    print("4) RL 环境/训练闭环...")
    r_mat = np.vstack([np.diff(np.log(df["close"].values)) for df in bars_by_symbol.values()]).T
    sc_mat = rng.uniform(0, 1, r_mat.shape)
    mkt = r_mat.mean(axis=1)
    rl_train.train(r_mat[:300], sc_mat[:300], mkt[:300],
                   {"rl": {"max_weight": 0.3, "lambda_drawdown": 1.0,
                           "lambda_turnover": 0.3, "fee_rate": 0.0013, "seed": 1}},
                   Path(tmp), "smoke", timesteps=1500)
    print("   PPO 训练完成")

    print("全部冒烟测试通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
