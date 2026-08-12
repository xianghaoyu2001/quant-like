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
                     start: str | None = None, end: str | None = None) -> dict[str, pd.DataFrame]:
    """批量加载日线（一次 SQL IN 查询，替代逐只往返——5533 只训练的关键提速）。
    P：start/end 可空——增量特征缓存需要全历史日线。"""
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
    """RL 评分窗口起点：训练集最后一个含标签交易日（≈end-label_h 交易日）次日。

    forward_returns 需要未来 h 日 → 最后 h 个交易日无标签被 dropna，有效训练截止
    ≈ end - label_h 交易日；RL 从其后评分（这些特征行模型未参与 fit，无 in-sample
    泄漏）。旧实现从 end 本身（=MAX(trade_date)）之后找 label_h+embargo 个交易日
    → 恒无 → RL 顺带重训永死（2026-08-04 审计 H5：RL 3 天未更新）。
    """
    dates = [r["trade_date"] for r in store.query(
        "SELECT DISTINCT trade_date FROM daily_bar WHERE trade_date<=? "
        "ORDER BY trade_date DESC LIMIT ?", (end, label_h + 1))]
    if len(dates) < label_h + 1:
        return None
    cutoff = dates[-1]
    after = store.query(
        "SELECT DISTINCT trade_date FROM daily_bar WHERE trade_date>? "
        "ORDER BY trade_date LIMIT ?", (cutoff, label_h))
    return after[0]["trade_date"] if len(after) >= label_h else None


def _walk_forward_metrics(labeled: pd.DataFrame, params: dict, h: int,
                          model_dir: Path, folds: int = 4,
                          categorical_feature: list[str] | None = None,
                          rank_target_col: str | None = None,
                          target_col: str = "ret_fwd_excess",
                          use_ranker: bool = False,
                          engine: str = "lightgbm",
                          industry_map: dict[str, str] | None = None) -> dict | None:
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
                              use_ranker=use_ranker, groups_train=groups_tr,
                              groups_valid=groups_te, rank_group_cols=keys,
                              save_artifact=False, categorical_feature=categorical_feature,
                              rank_target_col=rank_target_col, target_col=target_col,
                              n_seeds=1, engine=engine, industry_map=industry_map)
        if art.metrics.get("ic_valid") is not None:
            out.append(art.metrics)
        # P（2026-08-07）：逐折释放该折切片（~840k 行 ≈ 0.8GB）——cv 阶段
        # labeled 全量驻留 + 每折 tr/te + 双引擎 dataset 在 16GB 机器上叠加
        # OOM（final3 崩在 vstack 1.13GB 分配，机器负载时临界）
        del tr, te
        import gc as _gc_cv
        _gc_cv.collect()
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

    bars_by_symbol = _bars_from_store(store, symbols, dv)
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

    # 指数相对特征（沪深300，as-of，全历史供增量缓存）
    idx_rows = store.load_bars("000300", dv)
    index_bars = None
    if len(idx_rows) >= 100:
        index_bars = pd.DataFrame(idx_rows)
        index_bars["trade_date"] = pd.to_datetime(index_bars["trade_date"])

    # 行业映射（P1-7；数据源不可用时为空，特征管线自动降级）
    from aiq.data.industry import load_industry_map
    industry_map = load_industry_map(store)
    # 情绪快照（P1-10）：历史回填后训练特征含情绪列，与实盘列集一致
    from aiq.features.pipeline import load_sentiment_by_date
    # 特征增量缓存（P：全历史原始特征 + 每日增量追加；情绪/横截面读取时后处理，
    # 情绪回填无需删缓存；改特征代码自动失效（缓存键含 mtime））
    from aiq.features.pipeline import (build_market_state, compute_features_cached,
                                       feature_cache_path)
    cache_file = feature_cache_path(cfg["paths"]["data_dir"], dv)
    # P：市场状态表（牛熊 regime 特征；训练用全市场日线宽度，as-of）
    market_state = build_market_state(index_bars, bars_by_symbol=bars_by_symbol,
                                      sentiment_by_date=load_sentiment_by_date(store))
    # P：特征并行（ml.feature_workers>1 时进程池；本机 0=串行，远程大内存启用）
    _fw = int(cfg["ml"].get("feature_workers", 0) or 0)
    features = compute_features_cached(bars_by_symbol, fund_by_symbol, cache_file,
                                       index_bars=index_bars, industry_map=industry_map,
                                       sentiment_by_date=load_sentiment_by_date(store),
                                       market_state_by_date=market_state,
                                       feature_version="train", workers=_fw or None)
    logger.info("特征表 %d 行 x %d 列（缓存 %s）", len(features),
                len(lgb_model.feature_columns(features)),
                "命中" if Path(cache_file).exists() else "新建")
    if features.empty:
        raise RuntimeError("特征表为空")
    prog("特征", 30, f"特征表 {len(features)} 行 x {len(lgb_model.feature_columns(features))} 列")

    bt = cfg["backtest"]
    cost_rate = 2 * bt["commission_rate"] + bt["stamp_tax_rate"] + 2 * bt["slippage"]
    labeled = make_labels(features, bars_by_symbol, cfg["ml"]["label_h"],
                          cfg["ml"]["label_threshold"], cost_rate=cost_rate)
    # P（2026-08-07 性能 + HuntPipeline 修复）：训练前释放特征大帧（5.9M×109
    # float32 ≈ 2.5GB）——训练峰值由分块 scaler + 后处理原地化控制后，features
    # 驻留仍是 16GB 机器 OOM 的边际压力。RL 顺带重训在注册后从缓存重载
    # （见 RL 段），不再直接引用本变量。
    del features
    import gc as _gc
    _gc.collect()
    labeled = labeled[labeled["ret_fwd_excess"].notna()].reset_index(drop=True)
    # P（2026-08-10 Alpha v2 路线 Experiment 1）：市值中性标签——每日截面
    # OLS（ret_fwd_excess ~ market_cap）残差作为训练目标。实证：原模型
    # 市值中性 IC=0.0000（全部预测力来自小市值暴露）——残差化后模型只能
    # 学市值外信息（真正 alpha 候选）。配置 ml.residual_neutral_size=true 启用。
    _target_col = "ret_fwd_excess"
    if bool(cfg.get("ml", {}).get("residual_neutral_size", False)) \
            and "f_market_cap" in labeled.columns:
        try:
            labeled["ret_fwd_neutral"] = np.nan
            _cap = pd.to_numeric(labeled["f_market_cap"], errors="coerce")
            for _dt, _g in labeled.groupby("date"):
                _sub = pd.DataFrame({
                    "y": pd.to_numeric(_g["ret_fwd_excess"], errors="coerce"),
                    "cap": _cap.loc[_g.index]}).dropna()
                if len(_sub) < 30:
                    continue
                _X = np.column_stack([np.ones(len(_sub)),
                                     np.log1p(_sub["cap"].to_numpy())])
                _y = _sub["y"].to_numpy()
                _beta, *_ = np.linalg.lstsq(_X, _y, rcond=None)
                labeled.loc[_sub.index, "ret_fwd_neutral"] = _y - _X @ _beta
            _n = int(labeled["ret_fwd_neutral"].notna().sum())
            logger.info("市值中性标签生成: %d 行（占比 %.1f%%）", _n, _n / len(labeled) * 100)
            if _n > len(labeled) * 0.5:
                _target_col = "ret_fwd_neutral"
                # 特征删市值列（模型不再直接看到 size——与残差标签双保险）
                for _c in [c for c in labeled.columns
                           if "market_cap" in c or "f_size" in c]:
                    labeled = labeled.drop(columns=[_c])
        except Exception as _e:  # noqa: BLE001
            logger.warning("市值中性标签失败（回退 ret_fwd_excess）: %s", _e)
    # P（2026-08-09 参照 qlib instruments）：训练剔除 ST——实盘 universe
    # exclude_st=true，训练含 ST 造成训练-推理分布不匹配（ST 涨跌停 5%、
    # 不可交易）；instrument.is_st 为历史静态标记（近似）。
    try:
        _st = {str(r["symbol"]) for r in store.query(
            "SELECT symbol FROM instrument WHERE is_st=1")}
        if _st:
            _before = len(labeled)
            labeled = labeled[~labeled["symbol"].astype(str).isin(_st)]\
                .reset_index(drop=True)
            logger.info("训练剔除 ST 样本 %d 行（剩 %d）", _before - len(labeled), len(labeled))
    except Exception as _e:  # noqa: BLE001
        logger.warning("ST 过滤失败（继续全量）: %s", _e)
    # P（2026-08-09）：训练数据限定"数据全的股票"（上市久/行情完整）——实证：
    # 全量 5533 只（含次新/北交所/小票）cv IC≈0（信号被噪声稀释），同参数
    # 子样本（800 只大票）valid IC +0.056——训练-实盘 universe 分布匹配。
    try:
        _min_rows = int(cfg.get("ml", {}).get("train_min_bars", 1500))
        _long = {str(r["symbol"]) for r in store.query(
            "SELECT symbol FROM daily_bar GROUP BY symbol "
            f"HAVING COUNT(*) >= {_min_rows}")}
        if _long:
            _before = len(labeled)
            labeled = labeled[labeled["symbol"].astype(str).isin(_long)]\
                .reset_index(drop=True)
            logger.info("训练限定完整行情股票: %d → %d 行（>=%d 根）",
                        _before, len(labeled), _min_rows)
    except Exception as _e:  # noqa: BLE001
        logger.warning("行数过滤失败（继续全量）: %s", _e)
    # 增量缓存覆盖全历史 → 按训练窗口切分（旧逻辑由取数窗口隐式完成）
    _all_dates = sorted(labeled["date"].unique())
    _win = [d for d in _all_dates if start <= str(d) <= end]
    if len(_win) < len(_all_dates):
        labeled = labeled[labeled["date"].isin(_win)].reset_index(drop=True)
    logger.info("带标签样本 %d 行（窗口 %s ~ %s）", len(labeled), start, end)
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
        try:
            best = _tune(cfg, store, n_trials=int(tune_cfg.get("n_trials", 20)))
        except Exception as _te:  # noqa: BLE001
            best = None
            logger.warning("调参失败（降级用配置默认参数）: %s", _te)
        if best:
            params.update(best)
            logger.info("调参合并: %s", best)
        else:
            logger.warning("调参未产出参数，使用配置默认值")
    model_version = registry.gen_model_version()
    model_dir = Path(cfg["paths"]["data_dir"]) / "models"

    # Purged 时序 walk-forward 评估（不落盘；结果附加到注册 metrics，P1-6）
    cat_cols = ["f_industry_code"] if "f_industry_code" in labeled.columns else None
    use_ranker = bool(cfg["ml"].get("use_ranker", False))
    rank_tgt = "ret_fwd_risk_adj" if "ret_fwd_risk_adj" in labeled.columns else None
    # P（审查 P1 修复）：中性标签启用时 rank 目标与回归目标一致（原恒用
    # risk_adj——中性残差从未进入 LambdaRank 优化目标）
    if _target_col != "ret_fwd_excess" and _target_col in labeled.columns:
        rank_tgt = _target_col
    cv_report = _walk_forward_metrics(
        labeled, params, h, model_dir, int(cfg["ml"].get("cv_folds", 4)),
        categorical_feature=cat_cols, rank_target_col=rank_tgt,
        target_col=_target_col, use_ranker=use_ranker,
        engine=str(cfg["ml"].get("engine", "auto")),
        industry_map=industry_map)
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
        target_col=_target_col, categorical_feature=cat_cols, rank_target_col=rank_tgt,
        n_seeds=int(cfg["ml"].get("n_seeds", 1)),
        sample_halflife_days=int(cfg["ml"].get("sample_decay_halflife_days", 0)),
        calibrate=bool(cfg["ml"].get("calibrate_prob", False)),
        monotone_caps=bool(cfg["ml"].get("monotone_caps", False)),
        engine=str(cfg["ml"].get("engine", "auto")),
        industry_map=industry_map)
    if artifact.metrics.get("degenerate"):
        logger.error("训练产出退化模型 %s（预测近乎常数），放弃注册，保留现有模型", model_version)
        prog("完成", 100, "训练产出退化模型，已放弃注册", status="skipped")
        return "skipped_degenerate"
    prog("评估", 88, "模型评估与注册")
    metrics_json = dict(artifact.metrics)
    if cv_report:
        metrics_json["cv"] = cv_report
    # P：近 60 交易日验证集 IC（当前 regime 有效性监控；2026-06/07 高波动熊市
    # 里截面 IC 显著衰减，此指标暴露模型在当下行情的实时排序能力）
    try:
        from scipy.stats import spearmanr as _sp
        rv = valid_df.copy()
        rv["_pred"] = lgb_model.predict(artifact.path, rv)
        rdates = sorted(rv["date"].unique())[-60:]
        rv = rv[rv["date"].isin(rdates)]
        _tgt = "ret_fwd_excess"
        _ics = []
        for _, g in rv.groupby("date"):
            if len(g) >= 10:
                ic, _ = _sp(g["_pred"], g[_tgt])
                if not np.isnan(ic):
                    _ics.append(ic)
        if _ics:
            metrics_json["recent_ic_60d"] = float(np.mean(_ics))
            logger.info("近 60 交易日验证集 IC=%.4f（%d 天）",
                        metrics_json["recent_ic_60d"], len(_ics))
    except Exception as e:  # noqa: BLE001
        logger.warning("recent_ic_60d 计算失败（跳过）: %s", e)
    # P（2026-08-04 审计 H1 修正——TestCoverageAudit 发现原实现三处 bug：
    # ①metrics_json 在门检后才赋值→NameError；②recent_ic_60d 门先于计算→恒空；
    # ③cv 键名写错（'auc' 实为 'auc_mean'）→cv 门恒死）。现在移到指标就绪后。
    _m = artifact.metrics
    _gates: list[str] = []
    _min_auc = float(cfg.get("ml", {}).get("min_auc", 0.50))
    if _m.get("auc_y_buy") is not None and _m["auc_y_buy"] < _min_auc:
        _gates.append(f"auc_y_buy={_m['auc_y_buy']:.3f}<{_min_auc:.2f}")
    # P（审查修复）：cv AUC 门与配置 min_auc 对齐（回归目标 AUC 错位——
    # cv IC 0.060/ICIR 0.41 的模型 AUC 0.481 被硬编码 0.5 误杀）
    if cv_report and cv_report.get("auc_mean") is not None \
            and cv_report["auc_mean"] < _min_auc:
        _gates.append(f"cv_auc={cv_report['auc_mean']:.3f}<{_min_auc:.2f}")
    # P（2026-08-08 用户指出）：recent_ic_60d>0 的门在持续下跌市中数学上
    # 不可能过（反转失效 → 超跌继续跌 → IC 必然为负，旧模型 -0.0023 同被拦）
    # → 模型永远无法进化。改为容忍微负（-0.005 内视为弱市正常衰减），
    # 崩溃（<-0.5%）仍拒——相对门槛：比旧模型近端更好（-0.0009 vs -0.0023）
    # 的模型可过，但近端崩坏的模型仍被拦。
    _ic60_tol = float(cfg.get("ml", {}).get("recent_ic_60d_tolerance", -0.005))
    if (metrics_json.get("recent_ic_60d") is not None
            and metrics_json["recent_ic_60d"] <= _ic60_tol):
        _gates.append(f"recent_ic_60d={metrics_json['recent_ic_60d']:.4f}<={_ic60_tol:.3f}")
    _min_bi = int(cfg.get("ml", {}).get("min_best_iteration", 3))
    if _m.get("best_iteration") is not None and _m["best_iteration"] < _min_bi:
        _gates.append(f"best_iteration={_m['best_iteration']}<{_min_bi}")
    if _gates:
        logger.warning("注册质量门未通过（%s），放弃注册 %s，保留现有模型",
                       "；".join(_gates), model_version)
        prog("完成", 100, f"注册质量门未通过：{'；'.join(_gates)}", status="skipped")
        return "skipped_quality_gate"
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
        # P（2026-08-12 RL A/B 结论）：rl_weight 无决策价值（常数输出等权化，
        # 整年回测 -13.7pp）——禁用 RL 顺带重训（省训练时间 + 消除 _mkt_series
        # 报错噪音）；cfg rl.enabled=false 时同样跳过
        if not bool(cfg.get("rl", {}).get("enabled", True)):
            logger.info("RL 已禁用（rl.enabled=false），跳过顺带重训")
            return v
        prog("RL 重训", 92, "PPO 仓位模型顺带重训")
        # 只用 OOS 评分：模型训练截止日之后 label_h+embargo 个交易日开始（P1-2）
        oos_start = _rl_oos_start(store, end, h)
        if oos_start is None:
            logger.warning("模型训练截止后交易日不足，跳过 RL 顺带重训")
        else:
            # P（2026-08-07）：features 训练前已 del 释放内存（2.5GB）——
            # RL 从缓存重载（命中时仅后处理 ~10 分钟；不走 load_scored_pool
            # 的无缓存全市场重算，避免 dict 列表 OOM）
            from aiq.features.pipeline import compute_features_cached as _cfc_rl
            _rl_feats = _cfc_rl(bars_by_symbol, fund_by_symbol, cache_file,
                                index_bars=index_bars, industry_map=industry_map,
                                sentiment_by_date=load_sentiment_by_date(store),
                                market_state_by_date=market_state,
                                feature_version="train", workers=_fw or None)
            rl_path = train_rl_from_store(cfg, store,
                                          top_n=int(cfg["rl"].get("train_top_n", 20)),
                                          timesteps=int(cfg["rl"].get("train_timesteps", 300_000)),
                                          oos_start=oos_start,
                                          features=_rl_feats, bars_by_symbol=bars_by_symbol,
                                          index_bars=index_bars)
            if rl_path:
                logger.info("RL 模型已顺带重训: %s", rl_path)
            else:
                logger.warning("RL 顺带重训跳过（无评分/特征）")
    except Exception as e:  # noqa: BLE001
        logger.warning("RL 顺带重训失败（不影响 LGB 结果）: %s", e)

    prog("完成", 100, f"训练完成：{model_version}", status="done")
    return model_version
