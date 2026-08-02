"""训练管线：离线特征 → 标签 → Purged 时序切分 → LightGBM → 注册模型。"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from aiq.common.timezone import now
from aiq.common.task_lock import exclusive
from aiq.config import load_config
from aiq.data.provider import DataProvider
from aiq.data.sqlite_store import SqliteStore
from aiq.features.pipeline import compute_features_bulk
from aiq.ml import lgb_model, registry
from aiq.ml.cv import PurgedGroupTimeSeriesSplit
from aiq.ml.labels import make_labels

logger = logging.getLogger(__name__)


def _bars_from_store(store: SqliteStore, symbols: list[str], data_version: str,
                     start: str, end: str) -> dict[str, pd.DataFrame]:
    """批量加载日线（一次 SQL IN 查询，替代逐只往返——5533 只训练的关键提速）。"""
    out: dict[str, pd.DataFrame] = {}
    raw = store.load_bars_many(symbols, data_version, start=start, end=end)
    for sym, rows in raw.items():
        if len(rows) < 100:
            continue
        df = pd.DataFrame(rows)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df.sort_values("trade_date").reset_index(drop=True)
        out[sym] = df
    return out


def _rl_oos_start(store: SqliteStore, end: str, label_h: int) -> str | None:
    """RL 评分窗口起点：模型训练截止日 end 之后 label_h+embargo 个交易日（P1-2）。

    只用模型未见过的日期评分，避免 RL 学习 in-sample 分数；窗口不足返回 None。
    """
    after = store.query(
        "SELECT DISTINCT trade_date FROM daily_bar WHERE trade_date>? "
        "ORDER BY trade_date LIMIT ?", (end, label_h + 2))
    return after[label_h]["trade_date"] if len(after) >= label_h + 2 else None


def _walk_forward_metrics(labeled: pd.DataFrame, params: dict, h: int,
                          model_dir: Path, folds: int = 4,
                          categorical_feature: list[str] | None = None,
                          rank_target_col: str | None = None,
                          engine: str = "lightgbm") -> dict | None:
    """Purged 时序 walk-forward：每折训练并汇总 OOS IC/ICIR/AUC（P1-6）。

    不落盘模型文件（save_artifact=False）；结果供注册模型的 metrics 附加。
    """
    from aiq.ml.cv import PurgedGroupTimeSeriesSplit
    cv = PurgedGroupTimeSeriesSplit(n_splits=folds, purge=h, embargo=1)
    out = []
    for tr_idx, te_idx in cv.split(labeled):
        tr, te = labeled.iloc[tr_idx], labeled.iloc[te_idx]
        if len(te) < 100:
            continue
        keys = ["date", "board"] if "board" in tr.columns else ["date"]
        groups_tr = tr.sort_values(keys).groupby(keys).size().tolist()
        groups_te = te.sort_values(keys).groupby(keys).size().tolist()
        art = lgb_model.train(tr, te, dict(params), f"cv{len(out)}", model_dir,
                              use_ranker=True, groups_train=groups_tr,
                              groups_valid=groups_te, rank_group_cols=keys,
                              save_artifact=False, categorical_feature=categorical_feature,
                              rank_target_col=rank_target_col,
                              n_seeds=1, engine=engine)
        if art.metrics.get("ic_valid") is not None:
            out.append(art.metrics)
    if not out:
        return None
    aucs = [m["auc_y_buy"] for m in out if m.get("auc_y_buy") is not None]
    return {
        "folds": len(out),
        "ic_mean": float(np.mean([m["ic_valid"] for m in out])),
        "icir_mean": float(np.mean([m.get("icir_valid") or 0.0 for m in out])),
        "auc_mean": float(np.mean(aucs)) if aucs else None,
    }


def run_training(cfg: dict | None = None, start: str | None = None,
                 end: str | None = None) -> str:
    """执行训练，返回 model_version。"""
    from aiq.common.task_lock import exclusive
    return _run_training_impl(cfg, start, end)


@exclusive("train")
def _run_training_impl(cfg: dict | None, start: str | None, end: str | None) -> str:
    """执行训练，返回 model_version。"""
    from aiq.pipeline.progress import write_progress as _wp
    cfg = cfg or load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = registry.current_data_version()

    def prog(phase: str, pct: int, msg: str, status: str = "running", error: str | None = None):
        _wp(cfg, "train", phase, pct, msg, status=status, error=error)

    prog("准备", 5, "加载训练数据")
    # end 用库内日线的最大交易日（而非 wall-clock 今天）：周末/节假日/盘中
    # 训练窗口自动截止到最近真实数据，避免 train_end_date 声称到"今天"但实际
    # 无当日数据（audit HIGH 同款：freshness 用 wall-clock 会误判）。
    if end is None:
        r = store.query_one("SELECT MAX(trade_date) AS mx FROM daily_bar")
        end = r["mx"] if r and r["mx"] else now().strftime("%Y-%m-%d")
    years = cfg["ml"]["train_years"]
    start = start or (pd.Timestamp(end) - pd.Timedelta(days=365 * years + 30)).strftime("%Y-%m-%d")

    # universe：取库内 instrument（无则用快照代码）
    symbols = [r["symbol"] for r in store.query("SELECT symbol FROM instrument WHERE status='active'")]
    if not symbols:
        try:
            provider = DataProvider()
            symbols = provider.all_symbols()
        except Exception as e:  # noqa: BLE001
            logger.warning("代码表获取失败: %s", e)
    if not symbols:
        raise RuntimeError("无股票池，请先运行 init/抓取脚本")
    logger.info("训练股票池 %d 只，窗口 %s ~ %s", len(symbols), start, end)

    bars_by_symbol = _bars_from_store(store, symbols, dv, start, end)
    if not bars_by_symbol:
        raise RuntimeError("库内无日线数据，请先 scripts/fetch_daily.py 补数")
    logger.info("有日线的股票 %d 只", len(bars_by_symbol))
    prog("数据", 15, f"行情加载完成（{len(bars_by_symbol)} 只）")

    fund_by_symbol: dict[str, pd.DataFrame] = {}
    for sym in bars_by_symbol:
        f = pd.DataFrame(store.query(
            "SELECT * FROM fundamental WHERE symbol=? AND data_version=?",
            (sym, dv)))
        if not f.empty:
            f["announce_date"] = f["announce_date"].astype(str)
            fund_by_symbol[sym] = f.sort_values("announce_date")

    # 指数相对特征（沪深300，as-of）
    idx_rows = store.load_bars("000300", dv, start=start, end=end)
    index_bars = None
    if len(idx_rows) >= 100:
        index_bars = pd.DataFrame(idx_rows)
        index_bars["trade_date"] = pd.to_datetime(index_bars["trade_date"])

    # 行业映射（P1-7；数据源不可用时为空，特征管线自动降级）
    from aiq.data.industry import load_industry_map
    industry_map = load_industry_map(store)
    # 情绪快照（P1-10）：历史回填后训练特征含情绪列，与实盘列集一致
    from aiq.features.pipeline import _load_sentiment_by_date
    # 特征磁盘缓存：全量特征计算 ~25 分钟，训练迭代（调参/重跑）复用；
    # 缓存键含特征代码 mtime（改特征自动失效）
    import hashlib as _hl
    _fc_src = "".join(str(Path(f).stat().st_mtime)
                       for f in ("aiq/features/pipeline.py", "aiq/features/technical.py",
                                 "aiq/features/fundamental.py", "aiq/ml/labels.py"))
    _cache_dir = Path(cfg["paths"]["data_dir"]) / "cache"
    _cache_dir.mkdir(parents=True, exist_ok=True)
    _cache_key = _hl.md5(f"{start}|{end}|{dv}|{_fc_src}".encode()).hexdigest()[:16]
    _cache_file = _cache_dir / f"features_{_cache_key}.pkl"
    if _cache_file.exists():
        features = pd.read_pickle(_cache_file)
        logger.info("特征缓存命中: %s（%d 行）", _cache_file.name, len(features))
    else:
        features = compute_features_bulk(bars_by_symbol, fund_by_symbol, "train",
                                         index_bars=index_bars, industry_map=industry_map,
                                         sentiment_by_date=_load_sentiment_by_date(store))
        try:
            features.to_pickle(_cache_file)
            logger.info("特征缓存已写入: %s", _cache_file.name)
        except Exception as e:  # noqa: BLE001
            logger.warning("特征缓存写入失败（不影响训练）: %s", e)
    logger.info("特征表 %d 行 x %d 列", len(features), len(lgb_model.feature_columns(features)))
    if features.empty:
        raise RuntimeError("特征表为空")
    prog("特征", 30, f"特征表 {len(features)} 行 x {len(lgb_model.feature_columns(features))} 列")

    bt = cfg["backtest"]
    cost_rate = 2 * bt["commission_rate"] + bt["stamp_tax_rate"] + 2 * bt["slippage"]
    labeled = make_labels(features, bars_by_symbol, cfg["ml"]["label_h"],
                          cfg["ml"]["label_threshold"], cost_rate=cost_rate)
    labeled = labeled[labeled["ret_fwd_excess"].notna()].reset_index(drop=True)
    logger.info("带标签样本 %d 行", len(labeled))
    prog("标签", 40, f"带标签样本 {len(labeled)} 行")

    # 时序切分：前 80% 训练，后 20% 验证（边界 purge）
    h = cfg["ml"]["label_h"]
    dates = sorted(labeled["date"].unique())
    cut = int(len(dates) * 0.8)
    train_dates = set(dates[:max(cut - h, 1)])
    valid_dates = set(dates[cut + h:])
    train_df = labeled[labeled["date"].isin(train_dates)]
    valid_df = labeled[labeled["date"].isin(valid_dates)]
    if valid_df.empty or train_df.empty:
        raise RuntimeError("切分后训练/验证集为空")
    prog("训练", 50, f"时序切分完成（训练 {len(train_df)} / 验证 {len(valid_df)} 行）")

    import json as _json
    params = dict(cfg["ml"]["lgb_params"])
    # P1 Optuna 调参（可选，ml.tune.enabled=true 时训练前搜索最优参数）
    tune_cfg = cfg["ml"].get("tune", {}) or {}
    if tune_cfg.get("enabled", False):
        from aiq.ml.tuning import tune_params as _tune
        prog("调参", 48, "Optuna 超参搜索中（可配置 ml.tune.enabled=false 关闭）")
        best = _tune(cfg, store, n_trials=int(tune_cfg.get("n_trials", 20)))
        if best:
            params.update(best)
            logger.info("Optuna 参数合并: %s", best)
        else:
            logger.warning("Optuna 未产出参数，使用配置默认值")
    model_version = registry.gen_model_version()
    model_dir = Path(cfg["paths"]["data_dir"]) / "models"

    # Purged 时序 walk-forward 评估（不落盘；结果附加到注册 metrics，P1-6）
    cat_cols = ["f_industry_code"] if "f_industry_code" in labeled.columns else None
    rank_tgt = "ret_fwd_risk_adj" if "ret_fwd_risk_adj" in labeled.columns else None
    cv_report = _walk_forward_metrics(
        labeled, params, h, model_dir, int(cfg["ml"].get("cv_folds", 4)),
        categorical_feature=cat_cols, rank_target_col=rank_tgt,
        engine=str(cfg["ml"].get("engine", "auto")))
    if cv_report:
        logger.info("Walk-forward %d 折: IC=%.3f ICIR=%.2f AUC=%s",
                    cv_report["folds"], cv_report["ic_mean"],
                    cv_report["icir_mean"], cv_report["auc_mean"])
        prog("验证", 55, f"Walk-forward {cv_report['folds']} 折: "
                         f"IC={cv_report['ic_mean']:.3f}")

    # 排序目标：按 (日期, 板块) 分组（LambdaRank，板块内排名避免科创板高波动被压制）
    use_ranker = cfg["ml"].get("use_ranker", True)
    group_cols = ["date", "board"] if "board" in train_df.columns else ["date"]
    groups_train = train_df.sort_values(["date", "board"]).groupby(group_cols).size().tolist()
    groups_valid = valid_df.sort_values(["date", "board"]).groupby(group_cols).size().tolist()
    prog("训练", 70, "LightGBM 训练中...")
    # P1：多 seed 集成 / 样本时间衰减 / 单调约束 / 概率校准（均可配置）
    artifact = lgb_model.train(
        train_df, valid_df, params, model_version, model_dir,
        use_ranker=use_ranker, groups_train=groups_train,
        groups_valid=groups_valid, rank_group_cols=group_cols,
        categorical_feature=cat_cols, rank_target_col=rank_tgt,
        n_seeds=int(cfg["ml"].get("n_seeds", 1)),
        sample_halflife_days=int(cfg["ml"].get("sample_decay_halflife_days", 0)),
        calibrate=bool(cfg["ml"].get("calibrate_prob", False)),
        monotone_caps=bool(cfg["ml"].get("monotone_caps", False)),
        engine=str(cfg["ml"].get("engine", "auto")))
    if artifact.metrics.get("degenerate"):
        logger.error("训练产出退化模型 %s（预测近乎常数），放弃注册，保留现有模型", model_version)
        prog("完成", 100, "训练产出退化模型，已放弃注册", status="skipped")
        return "skipped_degenerate"
    prog("评估", 88, "模型评估与注册")
    metrics_json = dict(artifact.metrics)
    if cv_report:
        metrics_json["cv"] = cv_report
    store.register_model({
        "model_version": model_version, "kind": "lgb", "path": artifact.path,
        "trained_at": now().isoformat(),
        "params_json": _json.dumps(params, ensure_ascii=False),
        "metrics_json": _json.dumps(metrics_json, ensure_ascii=False),
        "train_end_date": end,
    })

    # 顺带重训 RL（PPO）仓位模型——否则调度器只更新 LightGBM，RL 永不自动更新。
    # RL 失败不阻塞 LGB 训练结果（try/except 包裹）。
    try:
        from scripts.train_rl import train_rl_from_store
        prog("RL 重训", 92, "PPO 仓位模型顺带重训")
        # 只用 OOS 评分：模型训练截止日之后 label_h+embargo 个交易日开始（P1-2）
        oos_start = _rl_oos_start(store, end, h)
        if oos_start is None:
            logger.warning("模型训练截止后交易日不足，跳过 RL 顺带重训")
        else:
            rl_path = train_rl_from_store(cfg, store,
                                          top_n=int(cfg["rl"].get("train_top_n", 20)),
                                          timesteps=int(cfg["rl"].get("train_timesteps", 60_000)),
                                          oos_start=oos_start)
            if rl_path:
                logger.info("RL 模型已顺带重训: %s", rl_path)
            else:
                logger.warning("RL 顺带重训跳过（无评分/特征）")
    except Exception as e:  # noqa: BLE001
        logger.warning("RL 顺带重训失败（不影响 LGB 结果）: %s", e)

    prog("完成", 100, f"训练完成：{model_version}", status="done")
    return model_version
