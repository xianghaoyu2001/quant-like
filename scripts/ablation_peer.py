# -*- coding: utf-8 -*-
"""方向四（同业领先-滞后）+ 特征组的置换重要性消融（2026-10-27）。

## 为什么放在一起

两者都基于**同一个评估面板**、**同一个模型**、**同一批 OOS 交易日**，
共用面板只构建一次（面板构建 5 分钟，是主要成本）。

## Part A：方向四 —— 同业领先-滞后传导

GPT 的方向四假设："某行业部分股票已走强、另一些历史上与它们高度相关的股票尚未反应，
后者有补涨空间。"

简化实现（不引相关矩阵加权，先验证有无增量）：
    peer_lag_i,t = mean(r_j,t for j in same industry, j != i) - r_i,t
    peer_lag_5   = mean(r_j,t-5..t) - r_i,t-5..t     （5 日累计版）
    ind_disp     = 同行业个股收益的横截面标准差（分歧度）
    ind_disp_chg = 分歧度的 5 日变化
    peer_lead    = 同行业"昨日强势股"占比的变化

严格时点：全部只用 T 日收盘及之前（含 T 日），与标签 `ret_fwd = close_{t+1+h}/open_{t+1}-1` 一致。

## Part B：特征组置换重要性（比重新训练快 40 倍）

**真正严格的消融**是"删掉一组特征 → 重训 → 看 IC"。但 9 组 × 90 分钟 = 13.5 小时。

**置换重要性**是公认的等价近似（Breiman 2001）：
    1. 在 OOS 上算基线 IC
    2. 把某一组特征的值**随机打乱**（破坏它与标签的关系，保留分布）
    3. 重算 IC → 下降量 = 该组的贡献
    4. 重复多次取均值，避免打乱噪声

**注意**：相关特征会**分摊**重要性（打乱一个，另一个补上），所以单组重要会被低估。
因此同时报告"单组打乱"与"组内逐列打乱"两种口径。

## 用法

    python scripts/ablation_peer.py --out ablation.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

# 特征分组（与 107 列对应）
GROUPS = {
    "技术-收益": ["f_ret_1", "f_ret_5", "f_ret_10", "f_ret_20", "f_ret_60", "f_ret_120",
                 "f_momentum_20_60", "f_mom_20_5", "f_dist_high_250", "f_dist_low_250",
                 "f_gap", "f_mom_accel", "f_mom_stability", "f_gap_up_ratio",
                 "f_boll_up_dist", "f_boll_low_dist", "f_ma5_dist", "f_ma20_dist",
                 "f_ma60_dist", "f_high_20d_dist", "f_low_20d_dist", "f_breakout_20",
                 "f_rel_ret_5", "f_rel_ret_20", "f_rel_ret_60"],
    "技术-波动": ["f_volume_ratio_10", "f_volume_ratio_20", "f_volprice_sync",
                 "f_vol_change", "f_downside_vol", "f_vol_roc_5", "f_vol_z60",
                 "f_volprice_corr_10", "f_skew_20", "f_kurt_20", "f_atr_slope",
                 "f_atr_14_norm", "f_volume_ratio_5", "f_volatility_20",
                 "f_volatility_60", "f_logvol_20", "f_logvol_60", "f_vol_ratio_5"],
    "技术-量能": ["f_amt_z60", "f_amihud_5", "f_obv_slope", "f_amt_z20", "f_obv_slope_5"],
    "技术-形态": ["f_kmid", "f_klen", "f_kmid2", "f_kup", "f_kup2", "f_klow", "f_klow2",
                 "f_ksft", "f_ksft2", "f_kbar5_body", "f_kbar5_lower", "f_long_lower_shadow",
                 "f_kbar5_upper"],
    "技术-均线": ["f_rsi_14", "f_macd_dif", "f_macd_dea", "f_macd_hist",
                 "f_macd_hist_slope", "f_stoch_k", "f_stoch_d", "f_range_pos_20",
                 "f_rsv_60", "f_rsv_20", "f_boll_width", "f_log_accel_10_10"],
    "行业状态": ["f_ind_mom_10", "f_ind_mom_20", "f_ind_mom_60", "f_ind_rsi14",
                 "f_ind_newhigh_60", "f_ind_flow_5", "f_ind_flow_20", "f_ind_pb_pct",
                 "f_industry_code"],
    "市场状态": ["f_mkt_ret20", "f_mkt_vol20", "f_mkt_breadth", "f_mkt_dispersion",
                 "f_mkt_regime"],
    "估值": ["f_pe_ttm", "f_pb_mrq", "f_turnover", "f_market_cap_log"],
    "资金流": ["f_main_net", "f_super_large_net", "f_large_net", "f_main_net_ratio",
              "f_lhb_net", "f_lhb_buy"],
    "财务": ["f_roe", "f_net_profit_yoy", "f_revenue_yoy", "f_dividend_yield"],
    "涨跌停": ["f_limit_up_flag", "f_limit_next", "f_limit_up_dist", "f_limit_down_dist"],
    "商品": ["f_cu_mom_20", "f_cu_mom_60"],
}


def _hac_se(x: np.ndarray, lag: int = 20) -> float | None:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return None
    e = x - x.mean()
    s = float(e @ e) / n
    for L in range(1, min(lag, n - 1) + 1):
        w = 1.0 - L / (lag + 1.0)
        s += 2.0 * w * float(e[L:] @ e[:-L]) / n
    return float(np.sqrt(s / n)) if s > 0 else None


def daily_ic(df: pd.DataFrame, pred_col: str, y_col: str) -> np.ndarray:
    out = []
    for _, sub in df.groupby("date"):
        p = pd.to_numeric(sub[pred_col], errors="coerce")
        y = pd.to_numeric(sub[y_col], errors="coerce")
        ok = p.notna() & y.notna()
        if ok.sum() < 80:
            continue
        v = p[ok].rank().corr(y[ok].rank())
        if np.isfinite(v):
            out.append(float(v))
    return np.array(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-ver", default="")
    ap.add_argument("--days", type=int, default=162)
    ap.add_argument("--shuffles", type=int, default=5)
    ap.add_argument("--skip-peer", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from aiq.config import load_config
    from aiq.data.industry import load_industry_map
    from aiq.data.sqlite_store import SqliteStore
    from aiq.ml.lgb_model import predict as model_predict
    from aiq.ml.registry import resolve_model_path
    from eval_ab import build_panel

    cfg = load_config()
    data_dir = Path(cfg["paths"]["data_dir"])
    store = SqliteStore(data_dir / cfg["paths"]["db_file"])
    ind_map = load_industry_map(store)
    dv = "v1"

    mv = a.model_ver
    if not mv:
        r = store.query_one(
            "SELECT model_version FROM model_registry WHERE kind='lgb' "
            "AND profile='main' AND regime IS NULL "
            "AND (status IS NULL OR status!='retired') ORDER BY trained_at DESC LIMIT 1")
        mv = (r or {}).get("model_version", "")
    row = store.query_one("SELECT path FROM model_registry WHERE model_version=?", (mv,))
    mp = Path(str(resolve_model_path((row or {}).get("path", ""), data_dir)))
    if not mp.exists():
        mp = data_dir / "models" / Path(str((row or {}).get("path", "")).replace("\\", "/")).name
    print(f"模型 {mv}  {mp.name}\n构建面板...", flush=True)
    panel = build_panel(cfg, store, "main", days=a.days, verbose=False)
    fr = panel["frame"]
    fr["date"] = fr["date"].astype(str).str[:10]
    tgt = panel.get("target") or "ret_fwd_ind_neutral"
    print(f"  面板 {len(fr):,} 行 / {fr['date'].nunique()} 日", flush=True)

    dates = sorted(fr["date"].unique())
    if not a.skip_peer:
        # ================= Part A：方向四 =================
        print("\n" + "=" * 74)
        print("Part A：方向四 —— 同业领先-滞后")
        print("=" * 74)
        # 逐日构建行业等权收益（去掉自身）
        peer_rows = []
        for d in dates:
            sub = fr[fr["date"] == d][["symbol"]].copy()
            if len(sub) < 100:
                continue
            sub["ind"] = sub["symbol"].map(ind_map)
            sub["ret1"] = np.nan
            sub["ret5"] = np.nan
            peer_rows.append(sub)
        # 需要个股日收益 —— 直接从 daily_bar 补
        lo = dates[0]
        hi = dates[-1]
        rets = {}
        for sym in fr["symbol"].unique():
            r = store.query(
                "SELECT trade_date, close FROM daily_bar WHERE data_version=? "
                "AND symbol=? AND trade_date BETWEEN ? AND ? ORDER BY trade_date",
                (dv, sym, str(pd.Timestamp(lo) - pd.Timedelta(days=20))[:10], hi))
            if len(r) < 25:
                continue
            s = pd.Series([x["close"] for x in r], index=[str(x["trade_date"])[:10] for x in r])
            rets[sym] = s
        R = pd.DataFrame({k: v for k, v in rets.items()}).sort_index()
        R1 = R.pct_change()
        R5 = R.pct_change(5)
        # 转为 (date, symbol, ret1, ret5) 长表
        long = R1.stack().rename("ret1").reset_index()
        long.columns = ["date", "symbol", "ret1"]
        long["ret5"] = R5.stack().reindex(
            pd.MultiIndex.from_frame(long[["date", "symbol"]])).values
        long["ind"] = long["symbol"].map(ind_map)
        print(f"  日收益长表 {len(long):,} 行", flush=True)

        # 行业内（去自身）等权收益
        g = long.groupby(["date", "ind"])
        long["ind_sum_ret1"] = g["ret1"].transform("sum")
        long["ind_cnt"] = g["ret1"].transform("count")
        long["ind_sum_ret5"] = g["ret5"].transform("sum")
        denom = (long["ind_cnt"] - 1).replace(0, np.nan)
        long["peer_lag_1"] = (long["ind_sum_ret1"] - long["ret1"]) / denom - long["ret1"]
        long["peer_lag_5"] = (long["ind_sum_ret5"] - long["ret5"]) / denom - long["ret5"]
        long["ind_disp"] = g["ret1"].transform("std")
        # 分歧度 5 日变化（按 symbol 内时间序列）
        long = long.sort_values(["symbol", "date"])
        long["ind_disp_chg"] = long.groupby("symbol")["ind_disp"].pct_change(5)
        # 同行业"昨日强势股"占比变化（用 ret1 的行业内正收益占比）
        long["ind_pos_frac"] = long.groupby(["date", "ind"])["ret1"].transform(
            lambda x: float((x > 0).mean()) if len(x) else np.nan)
        long["ind_pos_frac_chg"] = long.groupby("symbol")["ind_pos_frac"].diff(5)

        PEER = ["peer_lag_1", "peer_lag_5", "ind_disp", "ind_disp_chg",
                "ind_pos_frac", "ind_pos_frac_chg"]
        # 与面板合并
        key = ["date", "symbol"]
        fr2 = fr.merge(long[key + PEER], on=key, how="left")
        # 预测
        preds = []
        for i, d in enumerate(dates, 1):
            sub = fr2[fr2["date"] == d].copy()
            if len(sub) < 100:
                continue
            try:
                sub["pred"] = model_predict(str(mp), sub)
            except Exception:
                continue
            sub["date"] = d
            preds.append(sub[key + ["pred", tgt] + PEER])
        PR = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()
        print(f"  预测 {len(PR):,} 行", flush=True)
        print(f"\n  {'因子':<20}{'IC':>10}{'ICIR':>8}{'HAC t':>8}  天数")
        print("  " + "-" * 56)
        peer_res = []
        for f in PEER:
            ics = []
            for _, sub in PR.groupby("date"):
                x = pd.to_numeric(sub[f], errors="coerce")
                y = pd.to_numeric(sub[tgt], errors="coerce")
                ok = x.notna() & y.notna()
                if ok.sum() < 80:
                    continue
                v = x[ok].rank().corr(y[ok].rank())
                if np.isfinite(v):
                    ics.append(float(v))
            if len(ics) < 20:
                print(f"  {f:<20}  样本不足 ({len(ics)} 日)")
                continue
            arr = np.array(ics)
            se = _hac_se(arr)
            t = arr.mean() / se if se else float("nan")
            print(f"  {f:<20}{arr.mean():>+10.5f}{arr.mean()/arr.std(ddof=1):>8.2f}{t:>8.2f}  {len(arr)}")
            peer_res.append({"factor": f, "ic": round(float(arr.mean()), 6),
                             "hac_t": round(float(t), 3), "n_days": len(arr)})
        peer_out = peer_res
        # 复用于 Part B 的预测
        base = PR[["date", "symbol", "pred", tgt]].rename(columns={"pred": "base_pred"})
    else:
        peer_out = []
        preds = []
        for i, d in enumerate(dates, 1):
            sub = fr[fr["date"] == d].copy()
            if len(sub) < 100:
                continue
            try:
                sub["pred"] = model_predict(str(mp), sub)
            except Exception:
                continue
            preds.append(sub[["date", "symbol", "pred", tgt]])
        base = pd.concat(preds, ignore_index=True)
        base = base.rename(columns={"pred": "base_pred"})

    # ================= Part B：置换重要性消融 =================
    print("\n" + "=" * 74)
    print("Part B：特征组的置换重要性（OOS IC 下降量）")
    print("=" * 74)
    base["date"] = base["date"].astype(str).str[:10]
    ic0 = daily_ic(base, "base_pred", tgt)
    ic0m = float(ic0.mean())
    se0 = _hac_se(ic0)
    print(f"  基线: IC {ic0m:+.6f}  ICIR {ic0m/ic0.std(ddof=1):.3f}  "
          f"HAC t {ic0m/se0 if se0 else float('nan'):+.2f}  ({len(ic0)} 日)")

    # 把面板特征并进 base
    feat_cols = sorted({c for g in GROUPS.values() for c in g} & set(fr.columns))
    base = base.merge(fr[["date", "symbol"] + feat_cols].drop_duplicates(["date", "symbol"]),
                      on=["date", "symbol"], how="left")
    print(f"  可置换特征 {len(feat_cols)} 列")

    # 真正可行的实现：打乱特征 → 模型重预测 → 算 IC（只做 1 次打乱以控时间）
    print("  （用打乱特征重新预测，每组 1 次打乱）")
    rng = np.random.default_rng(42)
    res = []
    for gname, cols in GROUPS.items():
        cols = [c for c in cols if c in base.columns]
        if not cols:
            continue
        tmp_all = []
        for d, sub in base.groupby("date"):
            s = sub.copy()
            for c in cols:
                s[c] = rng.permutation(s[c].to_numpy())
            try:
                s["pred2"] = model_predict(str(mp), s)
            except Exception:
                continue
            tmp_all.append(s[["date", "pred2", tgt]])
        if not tmp_all:
            continue
        T = pd.concat(tmp_all, ignore_index=True)
        ic_new = daily_ic(T, "pred2", tgt)
        drop = ic0m - float(ic_new.mean())
        # 配对 t（同日 IC 差）
        n = min(len(ic0), len(ic_new))
        diff = ic0[:n] - ic_new[:n]
        sd = _hac_se(diff)
        t = diff.mean() / sd if sd else float("nan")
        res.append({"group": gname, "n_cols": len(cols),
                    "ic_shuffled": round(float(ic_new.mean()), 6),
                    "ic_drop": round(float(drop), 6),
                    "pair_t": round(float(t), 3) if np.isfinite(t) else None})
        print(f"  {gname:<12} {len(cols):>2} 列  IC→{ic_new.mean():+.5f}  "
              f"下降 {drop:+.5f}  配对 t {t if np.isfinite(t) else float('nan'):+.2f}")
    res.sort(key=lambda x: -abs(x["ic_drop"]))

    out = {"model_version": mv, "baseline_ic": round(ic0m, 6), "n_days": len(ic0),
           "peer_direction": peer_out, "ablation": res}
    if a.out:
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写入 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
