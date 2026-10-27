"""样本外（OOS）走前验证：检测过拟合 / 数据泄露 / 未来函数。

方法：时间序列滚动——每个 fold 只在 [start, T] 训练，在 (T, T+6mo] 上评估
（边界 purge=label_h），报告训练集/验证集/样本外 AUC 与 IC，并给出过拟合判定。
运行：python scripts/eval_oos.py [--n-folds 4] [--oos-months 6]
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from aiq.config import load_config  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402
from aiq.features.pipeline import compute_features_bulk  # noqa: E402
from aiq.ml import lgb_model, registry  # noqa: E402
from aiq.ml.labels import make_labels  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-folds", type=int, default=4)
    parser.add_argument("--oos-months", type=int, default=6)
    parser.add_argument("--train-window", type=int, default=0,
                        help="训练窗口年数（0=全部历史；如 3 则每折只用样本外起点前 3 年数据训练）")
    args = parser.parse_args()

    cfg = load_config()
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = registry.current_data_version()
    h = cfg["ml"]["label_h"]

    symbols = [r["symbol"] for r in store.query(
        "SELECT symbol FROM daily_bar WHERE data_version=? GROUP BY symbol HAVING COUNT(*)>700",
        (dv,))]
    bars_by_symbol: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        rows = store.load_bars(sym, dv)
        df = pd.DataFrame(rows)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        bars_by_symbol[sym] = df.sort_values("trade_date")
    fund_by_symbol: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        f = pd.DataFrame(store.query(
            "SELECT * FROM fundamental WHERE symbol=? AND data_version=?", (sym, dv)))
        if not f.empty:
            fund_by_symbol[sym] = f
    from aiq.features.pipeline import load_sentiment_by_date
    sentiment_by_date = load_sentiment_by_date(store)
    valuation_by_symbol: dict[str, pd.DataFrame] = {}
    try:
        for _sym, _rows in store.load_valuation_many(list(bars_by_symbol.keys()), dv).items():
            if _rows:
                valuation_by_symbol[_sym] = pd.DataFrame(_rows)
    except Exception as _e:  # noqa: BLE001
        print(f"估值加载失败（估值特征全 NaN）: {_e}")

    idx_rows = store.load_bars("000300", dv)
    index_bars = pd.DataFrame(idx_rows) if len(idx_rows) > 100 else None
    if index_bars is not None:
        index_bars["trade_date"] = pd.to_datetime(index_bars["trade_date"])
    from aiq.data.industry import load_industry_map
    from aiq.features.pipeline import build_market_state
    market_state = build_market_state(index_bars, bars_by_symbol=bars_by_symbol,
                                      sentiment_by_date=sentiment_by_date)
    print("构建特征表...")
    features = compute_features_bulk(bars_by_symbol, fund_by_symbol, "oos", index_bars=index_bars,
                                     sentiment_by_date=sentiment_by_date,
                                     industry_map=load_industry_map(store),
                                     market_state_by_date=market_state,
                                     valuation_by_symbol=valuation_by_symbol)
    labeled = make_labels(features, bars_by_symbol, h, cfg["ml"]["label_threshold"])
    labeled = labeled[labeled["ret_fwd_excess"].notna()].reset_index(drop=True)
    dates = sorted(labeled["date"].unique())
    print(f"样本 {len(labeled)} 行，时间 {dates[0]} ~ {dates[-1]}")

    params = dict(cfg["ml"]["lgb_params"])
    params["n_estimators"] = 400
    params.pop("early_stopping_rounds", None)

    fold_len = len(dates) // (args.n_folds + 1)
    print(f"\n=== OOS 走前验证（{args.n_folds} 折，每折样本外 {args.oos_months} 个月）===")
    all_reports = []
    for i in range(args.n_folds):
        t_end = (i + 1) * fold_len
        oos_end = min(t_end + args.oos_months * 21, len(dates))
        train_dates = set(dates[:max(t_end - h, 1)])
        if args.train_window:
            # 限制训练窗口：样本外起点前 N 年内的数据（模拟 train_years）
            win_start = pd.Timestamp(dates[max(t_end - h, 0)]) - pd.DateOffset(years=args.train_window)
            train_dates = {d for d in train_dates if pd.Timestamp(d) >= win_start}
        oos_dates = set(dates[t_end + h:oos_end])
        if not oos_dates:
            continue
        train_df = labeled[labeled["date"].isin(train_dates)]
        oos_df = labeled[labeled["date"].isin(oos_dates)]
        cols = lgb_model.dropna_cols(train_df)
        # 与生产一致（Codex P1）：LGBMRanker，按 (date, board) 分组，组内超额收益百分位 0-4 级
        import lightgbm as lgb
        from sklearn.preprocessing import StandardScaler
        keys = ["date", "board"] if "board" in train_df.columns else ["date"]
        tr = train_df.sort_values(keys).reset_index(drop=True)
        oo = oos_df.sort_values(keys).reset_index(drop=True)
        scaler = StandardScaler()
        tx = pd.DataFrame(scaler.fit_transform(tr[cols]), columns=cols)
        ox = pd.DataFrame(scaler.transform(oo[cols]), columns=cols)
        fillers = {c: float(tx[c].mean()) for c in cols if tx[c].isna().any()}
        for c, fv in fillers.items():
            tx[c] = tx[c].fillna(fv)
            ox[c] = ox[c].fillna(fv)
        groups_tr = tr.groupby(keys).size().tolist()
        groups_oo = oo.groupby(keys).size().tolist()

        def _grades(df: pd.DataFrame) -> pd.Series:
            pct = df.groupby(keys)["ret_fwd_excess"].rank(pct=True)
            return (pct * 5).astype(int).clip(0, 4).reset_index(drop=True)

        model = lgb.LGBMRanker(n_estimators=params["n_estimators"], objective="lambdarank",
                               verbose=-1, label_gain=list(range(5)),
                               **{k: v for k, v in params.items() if k != "n_estimators"})
        model.fit(tx, _grades(tr), group=groups_tr)
        train_pred = model.predict(tx)
        oos_pred = model.predict(ox)
        # 排序目标下 MAE 语义弱，改用秩相关 IC（与生产 P1-5 口径一致）
        # 2026-10-27 修复（审计 A13 / task-12 D13）：旧实现把全部 (date,symbol) 拍平做
        # 混池 Spearman —— 分数跨日尺度漂移 + 日期样本不均会把 IC 算成"跨日排序"，
        # 与生产 ic_valid（逐日截面 IC 再取均值）不可比。现统一逐日 IC 均值（eval_holdout）。
        from aiq.ml.eval_holdout import daily_cs_ic
        _tr_ic = daily_cs_ic(train_pred, tr["ret_fwd_excess"].to_numpy(),
                             tr["date"].to_numpy())
        _oo_ic = daily_cs_ic(oos_pred, oo["ret_fwd_excess"].to_numpy(),
                             oo["date"].to_numpy())
        train_ic = float(_tr_ic["ic_mean"]) if _tr_ic["ic_mean"] is not None else float("nan")
        ic = float(_oo_ic["ic_mean"]) if _oo_ic["ic_mean"] is not None else float("nan")
        auc = None
        if oo["y_buy"].notna().sum() > 20:
            m = oo["y_buy"].notna()
            if oo.loc[m, "y_buy"].nunique() > 1:
                auc = float(roc_auc_score(oo.loc[m, "y_buy"], oos_pred[m]))

        # ---- 实战指标：分层收益 / 多空 / 胜率 / top-K ----
        # 按预测分排序，取当日 top 20% 组与全市场，用未来 5 日绝对收益衡量选股效果
        oos_df = oo.assign(pred=oos_pred)
        oos_df = oos_df[oos_df["ret_fwd"].notna()]
        # 超额收益与绝对收益同时考察：分层用绝对收益（接近实战），IC 用超额（剥离 beta）
        top_ret, mkt_ret, spread_ret, hit_rate, top_k_ret = _layer_metrics(oos_df)
        report = {"fold": i + 1, "train_until": dates[max(t_end - 1, 0)],
                  "oos_start": dates[min(t_end + h, len(dates) - 1)],
                  "train_ic": round(train_ic, 4), "oos_ic": round(ic, 4),
                  "train_ic_days": int(_tr_ic["n_days"]),
                  "oos_ic_days": int(_oo_ic["n_days"]),
                  "oos_auc": round(auc, 4) if auc else None,
                  "top20_ret": top_ret, "mkt_ret": mkt_ret, "spread": spread_ret,
                  "hit_rate": hit_rate, "topk_ret": top_k_ret}
        all_reports.append(report)
        print(f"  折{i+1}: 训练至 {report['train_until']} / OOS {report['oos_start']} 起 | "
              f"train_IC={report['train_ic']} oos_IC={report['oos_ic']} "
              f"oos_AUC={report['oos_auc']} | "
              f"top20%={top_ret:.4f} vs 全市场={mkt_ret:.4f} spread={spread_ret:+.4f} "
              f"胜率={hit_rate:.3f} top10={top_k_ret:.4f}")

    if all_reports:
        ics = [r["oos_ic"] for r in all_reports if r["oos_ic"] is not None]
        aucs = [r["oos_auc"] for r in all_reports if r["oos_auc"] is not None]
        spreads = [r["spread"] for r in all_reports if r["spread"] is not None]
        hits = [r["hit_rate"] for r in all_reports if r["hit_rate"] is not None]
        mean_ic = float(np.mean(ics)) if ics else None
        mean_auc = float(np.mean(aucs)) if aucs else None
        mean_spread = float(np.mean(spreads)) if spreads else None
        mean_hit = float(np.mean(hits)) if hits else None
        print(f"\n平均 OOS IC: {mean_ic}  平均 OOS AUC: {mean_auc}  "
              f"平均分层利差(top20%-全市场): {mean_spread:+.4f}  平均胜率: {mean_hit}")
        if mean_auc is not None:
            if mean_auc < 0.48:
                print("判定：OOS AUC 低于 0.48 —— 模型无明显样本外 alpha（过拟合/信号弱风险高）")
            elif mean_auc > 0.55:
                print("判定：OOS AUC > 0.55 —— 样本外有信号，无明显过拟合")
            else:
                print("判定：OOS AUC 0.48~0.55 —— 弱信号，需谨慎使用")
        if mean_spread is not None:
            if mean_spread > 0.01:
                print("判定：top20% 组平均跑赢全市场 >1%（5日）—— 分层选股有效，信号有实战价值")
            elif mean_spread > 0:
                print("判定：top20% 组微幅跑赢全市场（0~1%）—— 有微弱分层效果")
            else:
                print("判定：top20% 组未跑赢全市场 —— 排序信号在实战层面无优势（IC 与实战脱节）")
    return 0


def _layer_metrics(oos_df: pd.DataFrame) -> tuple:
    """按预测分分层：top20% 组未来 5 日平均收益 vs 全市场，及胜率/top10。

    按日聚合（每日取当日预测分 top20%/top10，再跨日平均）——与实战
    "每个交易日选出 top20% 组合" 一致；避免预测分跨日漂移时高分日
    主导整个池子（方法论缺陷：整个 OOS 池一次 nlargest 会失真）。

    返回 (top_ret, mkt_ret, spread, hit_rate, top10_ret)。
    """
    if oos_df.empty or len(oos_df) < 20:
        return None, None, None, None, None
    mkt_ret = float(oos_df["ret_fwd"].mean())
    top_rets, hit_rets, top10_rets = [], [], []
    for _, day in oos_df.groupby("date", sort=True):
        if len(day) < 20:
            continue
        n_top = max(1, int(len(day) * 0.2))
        top = day.nlargest(n_top, "pred")
        top_rets.append(float(top["ret_fwd"].mean()))
        hit_rets.append(float((top["ret_fwd"] > 0).mean()))
        top10 = day.nlargest(10, "pred")
        top10_rets.append(float(top10["ret_fwd"].mean()))
    if not top_rets:
        return None, None, None, None, None
    top_ret = float(np.mean(top_rets))
    spread = top_ret - mkt_ret
    hit_rate = float(np.mean(hit_rets))
    top10_ret = float(np.mean(top10_rets))
    return (round(top_ret, 4), round(mkt_ret, 4), round(spread, 4),
            round(hit_rate, 3), round(top10_ret, 4))


if __name__ == "__main__":
    raise SystemExit(main())
