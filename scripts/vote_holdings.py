"""持仓算法表决（P：模型重训后用最新模型对持仓打分并给出横截面分位）。

用法: python scripts/vote_holdings.py [symbol1,symbol2,...]
默认持仓: 300680 隆盛科技 / 688307 中润光学 / 000977 浪潮信息 / 688825 长鑫科技
输出: 每只持仓的最新交易日 ML 分、全市场分位、信号方向。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore
from aiq.ml import lgb_model, registry

HOLDINGS = {
    "300680": "隆盛科技",
    "688307": "中润光学",
    "000977": "浪潮信息",
    "688825": "长鑫科技(新股)",
}


def main() -> int:
    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = registry.current_data_version()

    model_row = store.latest_model("lgb")
    if not model_row:
        print("无已注册模型")
        return 1
    model_path = registry.resolve_model_path(model_row["path"], cfg["paths"]["data_dir"])
    print(f"模型: {model_row['model_version']}  trained_at={model_row['trained_at']}")

    # ---- 加载全市场 bars（与训练同源）----
    symbols = [r["symbol"] for r in store.query("SELECT symbol FROM instrument WHERE status='active'")]
    bars_by_symbol: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        rows = store.load_bars(sym, dv)
        if len(rows) < 100:
            continue
        df = pd.DataFrame(rows)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        bars_by_symbol[sym] = df
    print(f"加载行情 {len(bars_by_symbol)} 只")

    fund_by_symbol: dict[str, pd.DataFrame] = {}
    for sym in bars_by_symbol:
        f = pd.DataFrame(store.query(
            "SELECT * FROM fundamental WHERE symbol=? AND data_version=?", (sym, dv)))
        if not f.empty:
            f["announce_date"] = f["announce_date"].astype(str)
            fund_by_symbol[sym] = f.sort_values("announce_date")

    idx_rows = store.load_bars("000300", dv)
    index_bars = None
    if len(idx_rows) >= 100:
        index_bars = pd.DataFrame(idx_rows)
        index_bars["trade_date"] = pd.to_datetime(index_bars["trade_date"])

    from aiq.data.industry import load_industry_map
    from aiq.features.pipeline import (build_market_state, compute_features_cached,
                                       feature_cache_path, load_sentiment_by_date)
    sentiment_by_date = load_sentiment_by_date(store)
    market_state = build_market_state(index_bars, bars_by_symbol=bars_by_symbol,
                                      sentiment_by_date=sentiment_by_date)
    cache_file = feature_cache_path(cfg["paths"]["data_dir"], dv)
    features = compute_features_cached(
        bars_by_symbol, fund_by_symbol, cache_file, index_bars=index_bars,
        industry_map=load_industry_map(store), sentiment_by_date=sentiment_by_date,
        market_state_by_date=market_state, feature_version="train")
    print(f"特征表 {len(features)} 行")

    last_date = features["date"].max()
    day = features[features["date"] == last_date].copy()
    print(f"表决日期: {last_date}（全市场 {len(day)} 只）")

    preds = lgb_model.predict(model_path, day)
    day["pred"] = preds.values
    day["pct"] = day["pred"].rank(pct=True)
    day["z"] = (day["pred"] - day["pred"].mean()) / day["pred"].std()

    print(f"\n{'代码':<8}{'名称':<14}{'ML分':>8}{'分位%':>8}{'Z值':>8}  信号")
    for sym, name in HOLDINGS.items():
        row = day[day["symbol"] == sym]
        if row.empty:
            print(f"{sym:<8}{name:<14}  无特征（新股/停牌/样本不足）")
            continue
        r = row.iloc[0]
        pct, z = r["pct"] * 100, r["z"]
        if pct >= 70:
            sig = "买入"
        elif pct >= 55:
            sig = "偏多"
        elif pct >= 45:
            sig = "中性"
        elif pct >= 30:
            sig = "偏空"
        else:
            sig = "卖出"
        print(f"{sym:<8}{name:<14}{r['pred']:>8.4f}{pct:>7.1f}%{z:>8.2f}  {sig}")

    # 参考：当日全市场 top/bottom 示例
    top = day.nlargest(3, "pred")[["symbol", "pred", "pct"]]
    print("\n当日模型最看好 3 只:", ", ".join(f"{s}({pct * 100:.0f}%)" for s, _, pct in top.values))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
