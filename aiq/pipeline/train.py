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
from aiq.ml.lgb_model import ModelArtifact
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


def _walk_forward_metrics(labeled: pd.DataFrame, params: dict, h: int,
                          model_dir: Path, folds: int = 4,
                          categorical_feature: list[str] | None = None,
                          rank_target_col: str | None = None,
                          target_col: str = "ret_fwd_excess",
                          use_ranker: bool = False,
                          fit_labels: str = "continuous",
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
                              fit_labels=fit_labels,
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
    report = {
        "folds": len(out),
        "ic_mean": float(np.mean([m["ic_valid"] for m in out])),
        "icir_mean": float(np.mean([m.get("icir_valid") or 0.0 for m in out])),
        "auc_mean": float(np.mean(aucs)) if aucs else None,
    }
    # 用 walk-forward 各折的稳健树数中位数做最终回灌的默认树数。
    # 终端 20% 窗口只用于诚实 OOS 评分，不再单独决定最终复杂度。
    fold_best = [int(m["best_iteration"]) for m in out
                 if int(m.get("best_iteration") or 0) > 0]
    if fold_best:
        report["best_iteration_by_fold"] = fold_best
        report["best_iteration"] = int(np.ceil(np.median(fold_best)))
    return report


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
    # P（2026-08-13 补估值数据）：逐日估值（pe/pb/ps/换手率）接入特征——
    # fundamental 表 pe/pb 历史全 NULL，估值维度缺失；baostock 免费补。
    valuation_by_symbol: dict[str, pd.DataFrame] = {}
    try:
        val_rows = store.load_valuation_many(list(bars_by_symbol.keys()), dv)
        for sym, rows in val_rows.items():
            if rows:
                valuation_by_symbol[sym] = pd.DataFrame(rows)
    except Exception as _e:  # noqa: BLE001
        logger.warning("估值数据加载失败（估值特征全 NaN）: %s", _e)
    logger.info("估值数据覆盖 %d 只（共 %d 只）", len(valuation_by_symbol),
                len(bars_by_symbol))
    # P：特征并行（ml.feature_workers>1 时进程池；本机 0=串行，远程大内存启用）
    _fw = int(cfg["ml"].get("feature_workers", 0) or 0)
    # P（2026-08-21 M4 行业动量）：bars_by_symbol 即全市场 → 同口径构建，
    # 与实盘 FeatureStage 的 store 全市场查询 population 一致
    from aiq.features.pipeline import build_industry_momentum
    ind_mom = build_industry_momentum(bars_by_symbol, industry_map)
    logger.info("行业动量字典: %d 个交易日", len(ind_mom))
    # P（2026-08-24 行业状态特征）：资金流（E 盘深历史 2021-07 起）+ 估值长表
    # → 行业聚合状态（flow 强度/NEWHIGH 占比/RSI 中位/PB 分位）。全市场同口径。
    from aiq.features.pipeline import build_industry_state
    try:
        _ff = pd.DataFrame(store.query(
            "SELECT trade_date, symbol, main_net, amount FROM fund_flow_daily"))
    except Exception as _e:  # noqa: BLE001
        logger.warning("资金流长表加载失败（flow 特征全 NaN）: %s", _e)
        _ff = None
    try:
        _pv = pd.DataFrame(store.query(
            "SELECT trade_date, symbol, pb_mrq FROM daily_valuation "
            "WHERE pb_mrq IS NOT NULL"))
    except Exception as _e:  # noqa: BLE001
        logger.warning("估值长表加载失败（pb 分位特征全 NaN）: %s", _e)
        _pv = None
    try:
        _cu = pd.DataFrame(store.query(
            "SELECT trade_date, symbol, close FROM commodity_daily"))
    except Exception as _e:  # noqa: BLE001
        logger.warning("商品期货表加载失败（铜动量特征全 NaN）: %s", _e)
        _cu = None
    ind_state = build_industry_state(bars_by_symbol, industry_map, _ff, _pv, _cu)
    logger.info("行业状态字典: %d 个交易日", len(ind_state))
    features = compute_features_cached(bars_by_symbol, fund_by_symbol, cache_file,
                                       index_bars=index_bars, industry_map=industry_map,
                                       sentiment_by_date=load_sentiment_by_date(store),
                                       market_state_by_date=market_state,
                                       valuation_by_symbol=valuation_by_symbol,
                                       industry_momentum_by_date=ind_mom,
                                       industry_state_by_date=ind_state,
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
    # 驻留仍是 16GB 机器 OOM 的边际压力。
    del features
    import gc as _gc
    _gc.collect()
    labeled = labeled[labeled["ret_fwd_excess"].notna()].reset_index(drop=True)
    # P（2026-08-24 行业编码实验）：ml.drop_features——训练前剔除指定特征列。
    # 背景：f_industry_code 以 17% gain 排第一，学到的是"训练窗口行业贝塔的
    # 过去式"（不可外推，主线切换期系统性看反）。cat_cols/scaler_cols 均按
    # "列存在才生效"自适应，推理 predict 按模型 cols 容错——无需配套改动。
    _drop = [c for c in (cfg.get("ml", {}).get("drop_features") or [])
             if c in labeled.columns]
    if _drop:
        labeled = labeled.drop(columns=_drop)
        logger.info("drop_features 生效，剔除 %d 列: %s", len(_drop), ",".join(_drop))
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
    # P（2026-08-25 行业中性标签·两层架构 P1）：按 (日期, 行业) 对超额收益去均值，
    # 训练目标变为"个股相对行业的 alpha"。根因链（Codex 第一性原理诊断实证）：
    # 行业间方差占目标方差 ~22%，静态 f_industry_code 因此成为标签代理
    # （电子滞涨霸榜/有色+19%被压制实锤）——行业轮动期系统性看反。中性化后：
    #   - f_industry_code 保留（不再能拟合行业涨跌，只学行业内因子交互）
    #   - 行业轮动的暴露交给配额层（每行业≤2）+ 偏离监控，不写进标签
    # 单股行业 alpha≡0（无行业内信息，自然退化）；下游 top_k+配额零改动。
    if bool(cfg.get("ml", {}).get("label_industry_neutral", False)) \
            and "f_industry_code" in labeled.columns:
        _ind_grp = ["date", "f_industry_code"]
        labeled["ret_fwd_ind_neutral"] = (
            labeled["ret_fwd_excess"]
            - labeled.groupby(_ind_grp)["ret_fwd_excess"].transform("mean"))
        _n_valid = int(labeled["ret_fwd_ind_neutral"].notna().sum())
        logger.info("行业中性标签生成: %d 行（占比 %.1f%%，目标列 ret_fwd_ind_neutral）",
                    _n_valid, _n_valid / max(len(labeled), 1) * 100)
        _target_col = "ret_fwd_ind_neutral"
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
            # P（2026-08-13 参数漂移修复）：传生产树数——调参 objective 与生产
            # 训练同 n_estimators（早停收敛），旧实现默认 300 树与生产 3000 树
            # 不匹配，lr 偏大导致全量训练退化
            _prod_n_est = int(params.get("n_estimators", 1000))
            best = _tune(cfg, store, n_trials=int(tune_cfg.get("n_trials", 20)),
                         n_estimators=_prod_n_est)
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
    fit_labels = str(cfg["ml"].get("fit_labels", "continuous"))
    rank_tgt = "ret_fwd_risk_adj" if "ret_fwd_risk_adj" in labeled.columns else None
    # P（审查 P1 修复）：中性标签启用时 rank 目标与回归目标一致（原恒用
    # risk_adj——中性残差从未进入 LambdaRank 优化目标）
    if _target_col != "ret_fwd_excess" and _target_col in labeled.columns:
        rank_tgt = _target_col
    cv_report = _walk_forward_metrics(
        labeled, params, h, model_dir, int(cfg["ml"].get("cv_folds", 4)),
        categorical_feature=cat_cols, rank_target_col=rank_tgt,
        target_col=_target_col, use_ranker=use_ranker,
        fit_labels=fit_labels,
        engine=str(cfg["ml"].get("engine", "auto")),
        industry_map=industry_map)
    if cv_report:
        logger.info("Walk-forward %d 折: IC=%.3f ICIR=%.2f AUC=%s",
                    cv_report["folds"], cv_report["ic_mean"],
                    cv_report["icir_mean"], cv_report["auc_mean"])
        prog("验证", 55, f"Walk-forward {cv_report['folds']} 折: "
                         f"IC={cv_report['ic_mean']:.3f}")
    tree_count_selection = str(
        cfg["ml"].get("tree_count_selection", "walk_forward_median"))
    # P（2026-08-16 内存）：cv 后释放 labeled 全表——train/valid/regime 子集均已
    # 物化；回灌重训的 concat 需要额外一份全窗口拷贝，先释放原表对冲（16GB 机器）
    del labeled
    _gc.collect()

    # 排序目标：按 (日期, 板块) 分组（LambdaRank，板块内排名避免科创板高波动被压制）
    # P（2026-08-12 ReviewModelTrain P3）：默认值与 cv 侧统一（False）——
    # 键缺失时两处不再分叉
    use_ranker = cfg["ml"].get("use_ranker", False)
    fit_labels_final = str(cfg["ml"].get("fit_labels", "continuous"))
    group_cols = ["date", "board"] if "board" in train_df.columns else ["date"]
    # P（2026-08-13 修复）：sort 键与 groupby 键统一用 group_cols——旧实现
    # sort_values(["date","board"]) 硬编码 board，当 board 列缺失时会 KeyError
    # （当前 make_labels 恒生成 board 所以未爆，但属隐患）
    prog("训练", 70, "LightGBM 训练中（全量保底 + 牛熊增强）...")
    # P（2026-08-13 分 regime 训练重构）：结构 = **全量单模型（保底） + 牛/熊专门模型（增强）**
    #   - 全量单模型（regime=NULL）：全样本训练，含 f_mkt_regime 特征（能感知市场状态）。
    #     neutral（震荡市）推理用它——震荡市样本少 + f_mkt_regime 剔除后数据同质，
    #     单独训 neutral 会早停 1 棵树退化（IC=0.0003 实测），全量模型有 0.068 IC 基线。
    #   - bull/bear 专门模型：实证 IC +31%（0.0645→0.0848，熊市 0.14 是单模型两倍）。
    #     因子权重在牛熊市方向反转，单模型被迫折中；分桶后各学各的。
    # 注册顺序：全量 → bull → bear。推理侧：neutral 用全量，bull/bear 用专门。
    trained: list[str] = []

    def _register(v: str, art: ModelArtifact, regime: str | None,
                  skip_cv_note: bool = True) -> bool:
        if art.metrics.get("degenerate"):
            logger.warning("模型 %s 训练退化（IC=%.3f），放弃注册",
                           v, art.metrics.get("ic_valid") or 0.0)
            return False
        metrics_json = dict(art.metrics)
        if cv_report:
            metrics_json["cv"] = cv_report
        store.register_model({
            "model_version": v, "kind": "lgb", "path": art.path,
            "trained_at": now().isoformat(),
            "params_json": _json.dumps(params, ensure_ascii=False),
            "metrics_json": _json.dumps(metrics_json, ensure_ascii=False),
            "train_end_date": art.metrics.get("train_end_date", end),
            "regime": regime,
        })
        trained.append(regime or "full")
        logger.info("模型注册: %s（regime=%s，IC=%.3f ICIR=%.2f%s）", v, regime or "全量",
                    art.metrics.get("ic_valid") or 0.0,
                    art.metrics.get("icir_valid") or 0.0,
                    " 回灌重训" if art.metrics.get("refit") else "")
        return True

    # P（2026-08-16 M1 全量回灌重训）：旧流程最终注册的是 80% 窗口的"选择模型"——
    # 最近 20%（一整年，且是 sample_decay 权重最高的样本）只用来早停选树数，
    # 从未参与训练。lgb_20260815 三件套 train_end_date=2025-08-06（部署于
    # 2026-08-15）实证。现改为标准做法：验证集确定 best_iteration 后，以固定
    # 树数在 train+valid 全窗口重训最终模型；注册的 metrics 仍是选择模型在
    # 验证集上的诚实 OOS 指标（标 refit=true），回灌模型的指标不可作 OOS 引用。
    refit_full = bool(cfg["ml"].get("refit_full", True))
    _fit_kw = {
        "use_ranker": use_ranker, "rank_group_cols": group_cols,
        "target_col": _target_col, "categorical_feature": cat_cols,
        "rank_target_col": rank_tgt,
        "fit_labels": fit_labels_final,
        "n_seeds": int(cfg["ml"].get("n_seeds", 1)),
        "sample_halflife_days": int(cfg["ml"].get("sample_decay_halflife_days", 0)),
        "calibrate": bool(cfg["ml"].get("calibrate_prob", False)),
        "monotone_caps": bool(cfg["ml"].get("monotone_caps", False)),
        "engine": str(cfg["ml"].get("engine", "auto")),
        "industry_map": industry_map,
    }

    def _train_register(tr: pd.DataFrame, va: pd.DataFrame, version: str,
                        regime: str | None) -> None:
        groups_tr = tr.sort_values(group_cols).groupby(group_cols).size().tolist()
        groups_va = va.sort_values(group_cols).groupby(group_cols).size().tolist()
        art_sel = lgb_model.train(tr, va, dict(params), f"{version}_sel", model_dir,
                                  groups_train=groups_tr, groups_valid=groups_va,
                                  **_fit_kw)
        art = art_sel
        if refit_full:
            terminal_it = int(art_sel.metrics.get("best_iteration") or 0)
            cv_it = int((cv_report or {}).get("best_iteration") or 0)
            if tree_count_selection == "walk_forward_median" and cv_it >= 1:
                best_it = cv_it
                tree_count_source = "walk_forward_median"
            else:
                best_it = terminal_it
                tree_count_source = "seed_median_terminal" \
                    if terminal_it >= 1 else "unavailable"
            if best_it >= 1:
                full_df = (pd.concat([tr, va], ignore_index=True)
                           .sort_values(group_cols).reset_index(drop=True))
                groups_full = full_df.groupby(group_cols).size().tolist()
                final_params = dict(params)
                final_params["n_estimators"] = best_it
                final_params["early_stopping_rounds"] = None   # 固定树数，无早停
                art = lgb_model.train(full_df, va, final_params, version, model_dir,
                                      groups_train=groups_full, groups_valid=groups_va,
                                      **_fit_kw)
                # 指标沿用选择模型的验证集口径（诚实 OOS）；train_end 为全窗口末日
                art.metrics = {**art_sel.metrics,
                               "refit": True,
                               "refit_n_estimators": best_it,
                               "selection_best_iteration": terminal_it,
                               "cv_best_iteration": cv_it or None,
                               "refit_tree_count_source": tree_count_source,
                               "train_end_date": str(full_df["date"].max())}
                logger.info("模型 %s 回灌树数=%d（来源=%s，终端选择树数=%s）",
                            version, best_it, tree_count_source,
                            terminal_it or "NA")
                del full_df
            else:
                logger.warning("模型 %s 无 best_iteration，跳过回灌（注册选择模型）", version)
        _register(version, art, regime)

    # 1) 全量单模型（保底；neutral 推理用）。用完整 train_df/valid_df，含 f_mkt_regime。
    _train_register(train_df, valid_df, model_version, None)

    # 2) bull / bear 专门模型（桶内训练，剔除 f_mkt_regime——桶内恒定无信息）
    regime_map = {"bull": 1.0, "bear": -1.0}
    for r_name, r_val in regime_map.items():
        tr = train_df[train_df["f_mkt_regime"] == r_val].reset_index(drop=True)
        va = valid_df[valid_df["f_mkt_regime"] == r_val].reset_index(drop=True)
        if len(tr) < 8000 or len(va) < 2000:
            logger.warning("regime %s 样本不足（训 %d/验 %d），跳过", r_name, len(tr), len(va))
            continue
        if "f_mkt_regime" in tr.columns:
            tr = tr.drop(columns=["f_mkt_regime"])
            va = va.drop(columns=["f_mkt_regime"])
        _train_register(tr, va, f"{model_version}_{r_name}", r_name)

    if not trained:
        logger.error("所有模型训练失败/退化，放弃本次重训")
        prog("完成", 100, "所有模型训练失败，保留现有模型", status="skipped")
        return "skipped_degenerate"

    prog("完成", 100, f"训练完成：{','.join(trained)}（全量保底 + 牛熊增强）", status="done")
    return model_version
