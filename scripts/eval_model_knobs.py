"""模型增强 A/B 重评估：对已关闭的 knob（ranker/monotone/calibrate）做实证对比。

背景：config.yaml 当前 use_ranker=false / monotone_caps=false / calibrate_prob=false，
注释声称均有反向证据。本脚本在子样本（约 600 只大票、4 折 Purged walk-forward）上
用生产同款 lgb_model.train() 重新对比，给出"是否值得开启"的实证建议。

注意：calibrate_prob 只在推理端做 isotonic 单调映射——数学上不可能改变 rank IC
（它只影响阈值语义，不影响排序）；故 A/B 仅对 use_ranker / monotone_caps 有意义。

运行：python scripts/eval_model_knobs.py [--max-symbols 600] [--folds 4]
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
from aiq.features.pipeline import compute_features_bulk  # noqa: E402
from aiq.ml import lgb_model, registry  # noqa: E402
from aiq.ml.cv import PurgedGroupTimeSeriesSplit  # noqa: E402
from aiq.ml.labels import make_labels  # noqa: E402


def _eval_config(train_df, valid_df, params, h, tmp_dir, *, use_ranker, monotone_caps,
                target_col="ret_fwd_excess", rank_target_col=None):
    """单折训练+验证，返回 (ic_valid, icir_valid, auc_y_buy)。"""
    keys = ["date", "board"] if "board" in train_df.columns else ["date"]
    groups_tr = train_df.sort_values(keys).groupby(keys).size().tolist()
    groups_te = valid_df.sort_values(keys).groupby(keys).size().tolist()
    cat_cols = ["f_industry_code"] if "f_industry_code" in train_df.columns else None
    art = lgb_model.train(
        train_df, valid_df, dict(params), "knob", tmp_dir,
        use_ranker=use_ranker, groups_train=groups_tr, groups_valid=groups_te,
        rank_group_cols=keys, save_artifact=False,
        categorical_feature=cat_cols, rank_target_col=rank_target_col,
        target_col=target_col, n_seeds=1, engine="lightgbm",
        monotone_caps=monotone_caps)
    m = art.metrics
    return m.get("ic_valid"), m.get("icir_valid"), m.get("auc_y_buy")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--max-symbols", type=int, default=600)
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--n-estimators", type=int, default=1000)
    args = p.parse_args()

    cfg = load_config()
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = registry.current_data_version()
    h = cfg["ml"]["label_h"]

    symbols = [r["symbol"] for r in store.query(
        "SELECT symbol FROM daily_bar WHERE data_version=? GROUP BY symbol "
        "HAVING COUNT(*)>900", (dv,))][:args.max_symbols]
    print(f"子样本 {len(symbols)} 只（>900 根日线）")
    if len(symbols) < 50:
        print("样本不足，跳过")
        return 1

    bars_by_symbol: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        df = pd.DataFrame(store.load_bars(sym, dv))
        if df.empty:
            continue
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        bars_by_symbol[sym] = df.sort_values("trade_date")
    fund_by_symbol: dict[str, pd.DataFrame] = {}
    for sym in bars_by_symbol:
        f = pd.DataFrame(store.query(
            "SELECT * FROM fundamental WHERE symbol=? AND data_version=?", (sym, dv)))
        if not f.empty:
            f["announce_date"] = f["announce_date"].astype(str)
            fund_by_symbol[sym] = f.sort_values("announce_date")
    idx_rows = store.load_bars("000300", dv)
    index_bars = pd.DataFrame(idx_rows) if len(idx_rows) > 100 else None
    if index_bars is not None:
        index_bars["trade_date"] = pd.to_datetime(index_bars["trade_date"])

    print("构建特征表...")
    features = compute_features_bulk(bars_by_symbol, fund_by_symbol, "knobs",
                                     index_bars=index_bars)
    labeled = make_labels(features, bars_by_symbol, h, cfg["ml"]["label_threshold"])
    labeled = labeled[labeled["ret_fwd_excess"].notna()].reset_index(drop=True)
    dates = sorted(labeled["date"].unique())
    print(f"样本 {len(labeled)} 行，时间 {dates[0]} ~ {dates[-1]}")

    params = dict(cfg["ml"]["lgb_params"])
    params["n_estimators"] = args.n_estimators

    # 配置组合（回归 vs 排序 × 单调约束开关）
    configs = [
        ("回归(现状)", dict(use_ranker=False, monotone_caps=False)),
        ("回归+单调", dict(use_ranker=False, monotone_caps=True)),
        ("排序LambdaRank", dict(use_ranker=True, monotone_caps=False)),
        ("排序+单调", dict(use_ranker=True, monotone_caps=True)),
    ]
    rank_tgt = "ret_fwd_risk_adj" if "ret_fwd_risk_adj" in labeled.columns else None

    cv = PurgedGroupTimeSeriesSplit(n_splits=args.folds, purge=h, embargo=1)
    tmp_dir = pathlib.Path(cfg["paths"]["data_dir"]) / "models"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    results = {name: {"ic": [], "icir": [], "auc": []} for name, _ in configs}
    for tr_idx, te_idx in cv.split(labeled):
        tr, te = labeled.iloc[tr_idx], labeled.iloc[te_idx]
        if len(te) < 100:
            continue
        for name, knob in configs:
            ic, icir, auc = _eval_config(
                tr, te, params, h, tmp_dir,
                use_ranker=knob["use_ranker"], monotone_caps=knob["monotone_caps"],
                rank_target_col=rank_tgt)
            if ic is not None:
                results[name]["ic"].append(ic)
            if icir is not None:
                results[name]["icir"].append(icir)
            if auc is not None:
                results[name]["auc"].append(auc)
        del tr, te

    print("\n=== 结果（N 折平均，子样本 walk-forward）===")
    print(f"{'配置':<18}{'OOS IC':>10}{'ICIR':>10}{'AUC':>10}{'折数':>6}")
    for name, _ in configs:
        r = results[name]
        n = len(r["ic"])
        ic = float(np.mean(r["ic"])) if r["ic"] else float("nan")
        icir = float(np.mean(r["icir"])) if r["icir"] else float("nan")
        auc = float(np.mean(r["auc"])) if r["auc"] else float("nan")
        print(f"{name:<18}{ic:>10.4f}{icir:>10.3f}{auc:>10.4f}{n:>6}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
