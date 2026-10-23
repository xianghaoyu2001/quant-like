# -*- coding: utf-8 -*-
"""评估特征窗口化重建 —— 原型与计时（决定 eval_holdout 的实现策略）。

目标：只重建「评估窗口 + 回看期」，跳过全历史 740 万行，避免 >60 分钟的 --full。
策略：缓存基础层（85 列，含全部滚动特征）→ 只筛窗口 → 手工合并 25 个上下文列。
"""
import os
import sys
import time
import glob
from pathlib import Path

os.environ.setdefault("AIQ_CONFIG", r"E:\aiq-portable\config\config.yaml")
os.environ.setdefault("AIQ_ENV", r"E:\aiq-portable\.env")
sys.path.insert(0, r"E:\ai-quant")

import numpy as np
import pandas as pd

T0 = time.time()
_last = [T0]


def tick(msg):
    now = time.time()
    print("[%6.1fs] (+%5.1fs) %s" % (now - T0, now - _last[0], msg), flush=True)
    _last[0] = now


def main():
    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore
    from aiq.ml import registry
    from aiq.features.pipeline import (build_industry_momentum, build_industry_state,
                                       build_market_state, load_sentiment_by_date,
                                       _add_board_flags, _add_sentiment, _add_industry_cs,
                                       _add_industry_momentum, _add_industry_state,
                                       _add_market_state, _add_snapshot_features,
                                       _add_valuation, _neutralize_snapshot_features,
                                       _to_float32)
    from aiq.ml.labels import make_labels
    from aiq.profiles import profile_spec

    cfg = load_config()
    dd = Path(cfg["paths"]["data_dir"])
    store = SqliteStore(dd / cfg["paths"]["db_file"])
    dv = registry.current_data_version()
    h = int(cfg["ml"]["label_h"])
    days = int(os.environ.get("EVAL_DAYS", "100"))
    LABEL_NEUTRAL = bool(cfg["ml"].get("label_industry_neutral", True))

    tick("配置/库连接")
    all_dates = [r["trade_date"] for r in store.query(
        "SELECT DISTINCT trade_date FROM daily_bar ORDER BY trade_date")]
    tick("交易日历 %d 天，末=%s" % (len(all_dates), all_dates[-1]))
    eval_dates = all_dates[-(days + h):-h]
    d0, d1 = eval_dates[0], eval_dates[-1]
    print("   评估窗口 %s ~ %s（%d 决策日，h=%d）" % (d0, d1, len(eval_dates), h))

    lookback_days = int(os.environ.get("LOOKBACK", "500"))
    val_bars_start = (pd.Timestamp(d0) - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    ctx_start = (pd.Timestamp(d0) - pd.Timedelta(days=70)).strftime("%Y-%m-%d")
    print("   bars/估值回看起点 %s ；后处理帧起点 %s" % (val_bars_start, ctx_start))

    # ---- 1) 基础层（缓存）----
    from aiq.features.pipeline import feature_cache_path
    cache = Path(feature_cache_path(str(dd), dv))
    if not cache.exists():
        cache = Path(max(glob.glob(str(dd / "cache" / "features_*.pkl")),
                         key=lambda p: Path(p).stat().st_mtime))
    t = time.time()
    base = pd.read_pickle(cache)
    tick("读缓存 %s  %s 行 × %d 列" % (cache.name, f"{len(base):,}", base.shape[1]))
    base["date"] = base["date"].astype(str)
    base["symbol"] = base["symbol"].astype(str).str.zfill(6)
    n0 = len(base)
    base = base[base["date"] >= ctx_start]
    tick("筛 ctx 窗口 %s 行（%.1f%% 保留）" % (f"{len(base):,}", 100 * len(base) / n0))
    print("   缓存日期范围:", base["date"].min(), "->", base["date"].max())

    # ---- 2) 窗口内全市场行情 ----
    t = time.time()
    rows = store.query(
        "SELECT symbol, trade_date, open, close FROM daily_bar "
        "WHERE trade_date >= ? AND data_version = ?", (val_bars_start, dv))
    bdf = pd.DataFrame(rows)
    del rows
    bdf["trade_date"] = bdf["trade_date"].astype(str)
    tick("读窗口日线 %s 行" % f"{len(bdf):,}")
    bars_all = {s: g[["trade_date", "open", "close"]].sort_values("trade_date")
                .reset_index(drop=True) for s, g in bdf.groupby("symbol", sort=False)}
    tick("构造 bars 字典 %d 只" % len(bars_all))

    idx = store.load_bars("000300", dv, start=val_bars_start)
    index_bars = pd.DataFrame(idx) if idx else None
    if index_bars is not None and not index_bars.empty:
        index_bars["trade_date"] = pd.to_datetime(index_bars["trade_date"])
    tick("指数 %s 行" % (0 if index_bars is None else len(index_bars)))

    from aiq.data.industry import load_industry_map
    industry_map = load_industry_map(store)
    tick("行业映射 %d 只 / %d 行业" % (len(industry_map), len(set(industry_map.values()))))

    # ---- 3) 三个 builder（全市场，窗口内）----
    ind_mom = build_industry_momentum(bars_all, industry_map)
    tick("行业动量字典 %d 日" % len(ind_mom))
    ff = pd.DataFrame(store.query(
        "SELECT trade_date, symbol, main_net, amount FROM fund_flow_daily "
        "WHERE trade_date >= ?", (val_bars_start,)))
    tick("资金流 %s 行" % f"{len(ff):,}")
    pv = pd.DataFrame(store.query(
        "SELECT trade_date, symbol, pb_mrq FROM daily_valuation "
        "WHERE pb_mrq IS NOT NULL AND trade_date >= ?", (val_bars_start,)))
    tick("估值长表 %s 行" % f"{len(pv):,}")
    try:
        cm = pd.DataFrame(store.query(
            "SELECT trade_date, symbol, close FROM commodity_daily WHERE trade_date >= ?",
            (val_bars_start,)))
    except Exception as e:
        print("   commodity 读取失败:", e)
        cm = None
    tick("商品 %s 行" % (0 if cm is None else len(cm)))
    ind_state = build_industry_state(bars_all, industry_map, ff, pv, cm)
    tick("行业状态字典 %d 日" % len(ind_state))
    del ff, pv, cm

    sentiment = load_sentiment_by_date(store, val_bars_start, all_dates[-1])
    tick("情绪快照 %d 日" % len(sentiment))
    mkt = build_market_state(index_bars, bars_by_symbol=bars_all,
                            sentiment_by_date=sentiment)
    tick("市场状态 %d 日" % len(mkt))

    # ---- 4) 估值（逐股 DataFrame）----
    val_by_sym = {}
    try:
        vrows = store.load_valuation_many(sorted(bars_all.keys()), dv,
                                         start=val_bars_start, end=all_dates[-1])
        val_by_sym = {s: pd.DataFrame(v) for s, v in vrows.items() if v}
    except Exception as e:
        print("   估值读取失败:", e)
    tick("估值逐股 %d 只" % len(val_by_sym))

    # ---- 5) 后处理（只对 ctx 窗口帧）----
    df = base
    df = _add_board_flags(df)
    df = _add_sentiment(df, sentiment)
    df = _add_industry_cs(df, industry_map)
    df = _add_industry_momentum(df, industry_map, ind_mom)
    df = _add_industry_state(df, industry_map, ind_state)
    df = _add_market_state(df, mkt)
    df = _add_snapshot_features(df, None)
    df = _add_valuation(df, val_by_sym)
    df = _neutralize_snapshot_features(df)
    df = _to_float32(df)
    tick("后处理完成 %s 行 × %d 列" % (f"{len(df):,}", df.shape[1]))

    import joblib
    art = joblib.load(dd / "models" / "lgb_lgb_20261023_053247_main.joblib")
    need = set(art["cols"])
    have = set(df.columns)
    print("   模型需要 %d 列，缺失 %d 列: %s" % (
        len(need), len(need - have), sorted(need - have)))

    # ---- 6) 评估窗口切片 + 标签 ----
    spec = profile_spec(cfg, "main")
    boards = tuple(str(b) for b in (spec.get("boards") or []))
    dd0 = df[df["date"].isin(eval_dates)]
    if boards:
        dd0 = dd0[dd0["symbol"].str[:3].isin(boards)]
    dd0 = dd0.copy()
    tick("评估窗口 %s 行 / %d 只 / %d 日" % (
        f"{len(dd0):,}", dd0["symbol"].nunique(), dd0["date"].nunique()))

    need_syms = sorted(dd0["symbol"].unique())
    bars_track = {s: bars_all[s] for s in need_syms if s in bars_all}
    lab = make_labels(dd0, bars_track, h, float(cfg["ml"].get("label_threshold", 0.03)),
                      cost_rate=0.0)
    lab = lab[lab["ret_fwd"].notna()]
    tick("带标签 %s 行" % f"{len(lab):,}")
    print("   每日样本中位:", int(lab.groupby("date").size().median()))

    if LABEL_NEUTRAL and "f_industry_code" in lab.columns:
        lab["ret_fwd_ind_neutral"] = (
            lab["ret_fwd_excess"]
            - lab.groupby(["date", "f_industry_code"])["ret_fwd_excess"].transform("mean"))
        mg = int((spec.get("ml") or {}).get("label_min_group",
                                           cfg["ml"].get("label_min_group", 5)))
        from aiq.ml.labels import binary_median_label
        yb, _t, _i = binary_median_label(lab, target_col="ret_fwd_ind_neutral",
                                        industry_col="f_industry_code",
                                        min_group_size=mg)
        lab["y_fit"] = yb

    # ---- 7) 预测 + IC ----
    from aiq.ml import lgb_model
    t = time.time()
    pred = lgb_model.predict(dd / "models" / "lgb_lgb_20261023_053247_main.joblib", lab)
    tick("预测完成")
    from scripts.evaluate_and_register_profiles import _daily_ic
    ic, icir, n = _daily_ic(pred, lab["ret_fwd_ind_neutral"], lab["date"])
    print("   IC(ind-neutral)=%+.4f  ICIR=%+.3f  days=%d" % (ic, icir, n))
    ic2, icir2, n2 = _daily_ic(pred, lab["ret_fwd"], lab["date"])
    print("   IC(raw)=%+.4f  ICIR=%+.3f  days=%d" % (ic2, icir2, n2))
    tick("总耗时")


if __name__ == "__main__":
    main()
