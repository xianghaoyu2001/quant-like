"""周期阶段化管线（P0-5）——run_cycle 的拆解实现。

原 cycle.py 是 400+ 行单函数、10 个阶段靠注释分隔、巨型 try/except。
本模块把每个阶段抽为独立 Stage 类：
  - 每阶段独立 try/except 降级（致命阶段抛 CycleFatal 终止周期）；
  - 每阶段独立可测（直接实例化传 fake ctx）；
  - 每阶段可配置跳过（config stages.<name>: false）。
对外 API 不变：run_cycle(now, dry_run, force) 在 cycle.py 保留薄壳。

阶段顺序：校验 → 快照 → 股票池 → 特征 → ML → LLM 池/新闻 → 智能体 → 聚合
→ 模拟盘 → 盘中告警 → 推送。
"""
from __future__ import annotations
import logging
import threading
import numpy as np
import pandas as pd
from aiq.ml import registry
from aiq.ml.lgb_model import predict as lgb_predict
from aiq.profiles import LEGACY, has_column
from aiq.signals.regime import detect_regime
from aiq.pipeline.stages._shared import (CycleContext, CycleFatal, Stage, ctx_profile)

logger = logging.getLogger(__name__)


def model_compat(metrics: dict, cfg: dict, cur_dv: str,
                 allow_legacy: set[str] | None = None) -> tuple[bool, list[str]]:
    """模型口径兼容检查（唯一实现，所有入口共用）。

    2026-10-27 修复（Codex 验收报告 §二.1）：
      - 旧实现每个入口各写一份检查，且**缺字段自动放行** → 不兼容模型可绕过；
      - 验收要求："所有入口共用同一套兼容检查；旧模型缺字段应由经过核验的
        迁移清单明确授权，不能自动视为兼容"。
    因此：
      - `data_version` / `label_h` / `label_mode` / 契约版本**缺失即不兼容**
        （除非模型名在 `allow_legacy` 显式白名单里）；
      - `_eval` 产物一律不兼容（评估用途）。
    返回 (ok, reasons)。
    """
    bad: list[str] = []
    ml_cfg = (cfg.get("ml") or {})
    want_h = int(ml_cfg.get("label_h", 20) or 20)
    want_lm = str(ml_cfg.get("label_mode", "forward") or "forward")
    want_cv = ""
    try:
        from aiq.features.pipeline import FEATURE_CONTRACT_VERSION as _fcv
        want_cv = str(_fcv)
    except Exception:  # noqa: BLE001
        want_cv = ""
    legacy = allow_legacy or set()

    dv = metrics.get("data_version")
    if dv is None:
        if not legacy:
            bad.append("缺 data_version")
    elif str(dv) != str(cur_dv):
        bad.append(f"dv={dv}≠{cur_dv}")
    h = metrics.get("label_h")
    if h is None:
        if not legacy:
            bad.append("缺 label_h")
    elif int(h) != want_h:
        bad.append(f"h={h}≠{want_h}")
    lm = metrics.get("label_mode")
    if lm is None:
        if not legacy:
            bad.append("缺 label_mode")
    elif str(lm) != want_lm:
        bad.append(f"lm={lm}≠{want_lm}")
    # 2026-10-27（Codex 联合验收 P1-6，**目标语义未入兼容检查**）：
    # 旧检查只看 data_version / label_h / label_mode / 契约版本。
    # 但 `fit_labels`（binary_median vs continuous）与 `label_industry_neutral`
    # 决定**模型在拟合什么**——把连续回归模型接进二值选股链，或把行业中性
    # 标签订的模型混进未中性实验，都会让分数含义与阈值失真。
    _fit_lab = metrics.get("fit_labels")
    _want_fit = str(ml_cfg.get("fit_labels", "continuous") or "continuous")
    if _fit_lab is None:
        if not legacy:
            bad.append("缺 fit_labels")
    elif str(_fit_lab) != _want_fit:
        bad.append(f"fit={_fit_lab}≠{_want_fit}")
    _ind_n = metrics.get("label_industry_neutral")
    if _ind_n is None:
        if not legacy:
            bad.append("缺 label_industry_neutral")
    else:
        _want_ind = bool(ml_cfg.get("label_industry_neutral", False))
        if bool(_ind_n) != _want_ind:
            bad.append(f"ind_neutral={_ind_n}≠{_want_ind}")

    cv = metrics.get("feature_contract_version")
    if want_cv:
        if cv is None:
            # 与 dv/h/lm 同语义：白名单只豁免"缺失"，不豁免"值错"——
            # 明确写了不同版本号的模型，无论是否白名单都不兼容。
            if not legacy:
                bad.append("缺 feature_contract_version")
        elif str(cv) != want_cv:
            bad.append(f"契约{cv}≠{want_cv}")
    return (len(bad) == 0, bad)


def latest_model_for(store, regime: str | None, profile: str) -> dict | None:
    """取该轨的模型（板块双轨）。

    查找顺序：本轨模型 → 并集冷启动模型（profile IS NULL）。
    第二步是**冷启动必由之路**：分轨改造刚上线、该轨专属模型还没训练出来时，
    回退到旧的并集模型让系统先跑起来（打分口径与新轨模型不同，会记 WARNING），
    训练完成并注册后自动切到本轨模型。

    兼容旧库/旧签名：`latest_model` 若不支持 profile 参数（另一任务正在加），
    自动回退到不带 profile 的调用——回退时日志明确告警，避免"静默用错轨模型"。
    """
    if profile == LEGACY:
        return store.latest_model("lgb", regime=regime)
    try:
        hit = store.latest_model("lgb", regime=regime, profile=profile)
    except TypeError:
        logger.warning("latest_model 尚不支持 profile 过滤（落回全局模型）：轨=%s", profile)
        return store.latest_model("lgb", regime=regime)
    if hit is not None:
        return hit
    # 冷启动回退：并集单模型（历史模型 profile 为 NULL）
    try:
        row = store.query_one(
            "SELECT * FROM model_registry WHERE kind='lgb' AND profile IS NULL "
            "AND (status IS NULL OR status!='retired') "
            "AND regime IS ? ORDER BY trained_at DESC LIMIT 1", (regime,))
    except Exception:  # noqa: BLE001
        row = None
    if row:
        logger.warning("轨 %s 无专属模型，回退并集冷启动模型 %s（建议尽快分轨重训）",
                       profile, row.get("model_version"))
    return row


class MlStage(Stage):
    name = "ML 推理"
    # P（2026-10-22 审计 E P0-4）：ML 失败必须致命。此前非 CycleFatal 异常被
    # run_stages 当"非致命"吞掉 → predictions 为空 → 聚合层照跑 → 风控只遍历
    # recs → 持仓止损整体失明，而 cycle_log 仍记 ok。
    fatal = True

    def run(self, ctx: CycleContext) -> None:
        # P（2026-08-13 分 regime 推理）：先检测当前 regime，选对应子模型——
        # 训练侧已按牛/熊/震荡各训一个模型（IC +31%）；无对应模型时回退
        # 全市场单模型（旧版）。regime 检测与 AggregateStage 同源（detect_regime
        # 纯函数，同样输入同样输出，幂等）。
        _regime = "neutral"
        try:
            _ib = ctx.view.market_index("000300") if ctx.view is not None else None
            _breadth = None
            if ctx.snapshot is not None and not ctx.snapshot.empty:
                _chg = pd.to_numeric(ctx.snapshot.get("change_pct"), errors="coerce").dropna()
                if len(_chg) > 10:
                    _breadth = float((_chg > 0).mean())
            _zt_avg = None
            try:
                _zrows = ctx.store.query(
                    "SELECT trade_date, COUNT(*) AS n FROM limit_up_pool "
                    "GROUP BY trade_date ORDER BY trade_date DESC LIMIT 20")
                if len(_zrows) >= 10:
                    _zt_avg = float(np.mean([r["n"] for r in _zrows]))
            except Exception:  # noqa: BLE001
                pass
            _regime = detect_regime(_ib, _breadth, _zt_avg)
        except Exception as _e:  # noqa: BLE001
            logger.warning("ML 阶段 regime 检测失败（neutral 兜底）: %s", _e)
        ctx.regime = _regime

        # P（2026-08-13 修复）：neutral（震荡市）不用分 regime 子模型——训练侧
        # 已不再单独训练 neutral（样本少且 f_mkt_regime 剔除后数据同质，LightGBM
        # 早停 1 棵树退化，IC≈0 实测）。neutral 直接回退全量单模型（含 f_mkt_regime
        # 特征，能感知市场状态，震荡市有 0.068 IC 基线）。牛/熊用专门模型增强。
        #
        # P0（2026-10-23 板块双轨一致性修复）：`ml.regime_models=false` 时训练侧
        # **只产出全量模型**，没有任何分轨 bull/bear 子模型。若这里仍按当日 regime
        # 去要子模型，会一路回退到 `profile IS NULL` 的**旧并集** bull/bear 模型
        # ——在 bull/bear 日（合计约 19%）双轨拆分被静默架空。
        # 因此开关关闭时必须直接取全量模型，不再走 regime 查找。
        # =====================================================================
        # 2026-10-27 修复（Codex 联合验收 P0-1：**模型入口检查有三个绕过路径**）
        # 审计实测真实 MlStage 路由：
        #   ① `_legacy` 在第 177 行使用、第 298 行才赋值 → UnboundLocalError 被
        #      `except` 吞成 warning → 回退检查实际未执行 → 仍预测最新 v2；
        #   ② bull/bear 子模型分支**完全跳过**兼容检查；
        #   ③ 显式 `ml.ensemble` 列表只查 path，不调 model_compat。
        # 现在：**共享状态与检查器前置到所有分支之前**，全部入口先解析成候选
        # 记录再过滤。异常不再保留不合格模型（fail-closed）。
        _ml_cfg0 = (ctx.cfg.get("ml") or {})
        _cur_dv0 = registry.current_data_version()
        _legacy = set(_ml_cfg0.get("legacy_compat_models") or [])
        _strict0 = bool(_ml_cfg0.get("strict_feature_contract", False))

        def _compat_row(_row) -> tuple[bool, list[str]]:
            """对一条注册表记录做口径检查（唯一入口，供所有分支复用）。"""
            import json as _jj
            try:
                _m0 = _jj.loads(_row.get("metrics_json") or "{}")
            except Exception:  # noqa: BLE001
                _m0 = {}
            _v0 = str(_row.get("model_version") or "")
            return model_compat(_m0, ctx.cfg, _cur_dv0,
                                allow_legacy={_v0} if _v0 in _legacy else set())

        # ===================================================================
        # 2026-10-27 04:00 复查（Codex 指令 A）：**补齐 profile / 用途限制**
        # 上一版 `_screen_latest` 的回退扫描只约束 regime、**没有 profile**：
        # 真实样例 main 合格 → star 合格 → main 最新 v2 错误，最终选了 **star**。
        # 且 `model_compat` 只看 metrics，无法验证用途：
        # 最新 `research_eval` 会被使用；显式 main 列表指定 star 也会被使用。
        # 现在：**所有入口统一走 `_row_ok`**（profile + regime + 用途 + 口径），
        # 用途在正式 purpose 字段就绪前用 `_eval` 后缀约定（Codex 已约定）。
        # 历史 profile=NULL 的行**不会**被自动当成当前轨（不自动跨轨迁移）。
        _WANT_PROFILE = ctx_profile(ctx)
        import json as _json2

        def _is_eval_purpose(_v: str) -> bool:
            """评估专用产物：`*_eval` / `*_eval_*` 后缀（用途协议未就绪前的等价检查）。"""
            _s = str(_v)
            return _s.endswith("_eval") or "_eval_" in _s

        def _row_ok(_row, _want_profile, _want_regime) -> tuple[bool, list[str]]:
            """完整注册记录检查：用途 → profile → regime → 口径。"""
            _bad: list[str] = []
            _ver = str(_row.get("model_version") or "")
            _p = _row.get("profile")
            _r = _row.get("regime")
            if _is_eval_purpose(_ver):
                _bad.append("用途=eval（评估产物不得进入实盘预测）")
            if _p != _want_profile:
                _bad.append(f"profile={_p}≠{_want_profile}")
            if (_r if _r is not None else None) != (_want_regime if _want_regime else None):
                _bad.append(f"regime={_r}≠{_want_regime}")
            _ok, _why = _compat_row(_row)
            if not _ok:
                _bad.extend(_why)
            return (not _bad), _bad

        def _screen_latest(_row, _where: str, _regime_key=None,
                           _want_profile=None):
            """完整记录检查通过才返回；否则**回退到较旧的合格模型**，全不合格则拒绝。"""
            _wp = _WANT_PROFILE if _want_profile is None else _want_profile
            if _row is not None:
                _ok, _why = _row_ok(_row, _wp, _regime_key)
                if _ok:
                    return _row
                logger.error("%s：模型 %s 不满足入参约束（%s）→ 继续查找较旧合格模型",
                             _where, _row.get("model_version"), ",".join(_why))
            # 回退扫描：**同一 profile** + 同 regime + active，按训练时间倒序
            try:
                _cands = ctx.store.query(
                    "SELECT model_version, path, trained_at, train_end_date, "
                    "metrics_json, profile, regime FROM model_registry "
                    "WHERE kind='lgb' AND (status IS NULL OR status!='retired') "
                    "AND profile = ? AND regime IS ? "
                    "ORDER BY trained_at DESC LIMIT 12",
                    (_wp, _regime_key))
            except Exception as _e3:  # noqa: BLE001
                logger.warning("%s：回退扫描失败 %s", _where, _e3)
                return None
            for _c in _cands:
                _ok2, _why2 = _row_ok(_c, _wp, _regime_key)
                if _ok2:
                    logger.warning(
                        "%s：最新模型不合格，**回退到较旧的合格模型 %s**"
                        "（profile=%s regime=%s）",
                        _where, _c.get("model_version"), _wp, _regime_key)
                    return dict(_c)
                logger.error("  候选 %s 也不满足（%s）",
                             _c.get("model_version"), ",".join(_why2))
            logger.error("%s：**无任何满足约束的模型** → 拒绝预测", _where)
            return None

        _use_regime_models = bool(ctx.cfg.get("ml", {}).get("regime_models", False))
        if (not _use_regime_models) or _regime == "neutral":
            latest = latest_model_for(ctx.store, None, ctx_profile(ctx))
            latest = _screen_latest(latest, "全量单模型", None, _WANT_PROFILE)
        else:
            latest = latest_model_for(ctx.store, _regime, ctx_profile(ctx))
            if latest is None or latest.get("profile") != ctx_profile(ctx):
                # 回退：无该轨该 regime 的子模型 → 取本轨全量模型
                # （绝不允许静默拿起并集模型：profile 不匹配即视为没找到）
                latest = latest_model_for(ctx.store, None, ctx_profile(ctx))
            # 2026-10-27（P0-1 ②）：bull/bear 子模型及其回退**同样**必须过检查
            latest = _screen_latest(latest, "regime 子模型/回退", _regime,
                                 _WANT_PROFILE)
        model_path = None
        if latest:
            model_path = registry.resolve_model_path(latest["path"],
                                                     ctx.cfg["paths"]["data_dir"])
            ctx.model_version = latest["model_version"]
        logger.info("ML 推理 轨=%s regime=%s 模型=%s", ctx_profile(ctx), _regime, ctx.model_version)
        # P（2026-08-07 HuntPipeline #6）：模型缺失/特征为空是系统性故障——
        # 旧实现静默降级（predictions 空）→ 聚合层无候选 → 风控规则只遍历
        # recs → 持仓止损整体失明且周期报 ok 无告警。显式致命，让调度器/
        # 告警可见，阻止"正常空转"。
        if not model_path or ctx.features is None or ctx.features.empty:
            raise CycleFatal(
                "无可用模型或特征为空：ML 推理不可用（持仓风控将失明），拒绝继续周期")
        # P（2026-08-07 混合推理）：cfg.ml.ensemble = [版本号...] 时多模型
        # rank-normalize 平均（predict_ensemble；被质量门拒但文件保留的模型
        # 也可列出）。回放/walk-forward 保持单模型演进语义，仅实盘周期用。
        from pathlib import Path as _Path
        ens = [str(v) for v in (ctx.cfg.get("ml", {}).get("ensemble") or []) if v]
        # 2026-10-27（P0-1 ③）：显式 ensemble 此前**只查 path**，不调 model_compat
        # —— 审计实测可以把指定的 v2 不合格模型直接送进 predict_ensemble。
        if ens:
            _kept_ens: list[str] = []
            _rej_ens: list[str] = []
            for _v in ens:
                _row_e = ctx.store.query_one(
                    "SELECT model_version, metrics_json, profile, regime "
                    "FROM model_registry WHERE model_version=? AND kind='lgb'",
                    (_v,))
                if _row_e is None:
                    _rej_ens.append(f"{_v}(不在注册表)")
                    continue
                # 2026-10-27 04:00（Codex A2）：显式列表**也**要过完整记录检查
                # —— 审计复现"显式 main 列表指定 star 模型也会被使用"。
                _ok_e, _why_e = _row_ok(_row_e, _WANT_PROFILE, None)
                if not _ok_e:
                    _rej_ens.append(f"{_v}({','.join(_why_e)})")
                    continue
                _kept_ens.append(_v)
            if _rej_ens:
                logger.error("显式 ensemble 排除不兼容成员: %s",
                             ",".join(_rej_ens))
                if _strict0:
                    raise CycleFatal(
                        f"显式 ensemble 含不兼容成员（strict 模式拒绝预测）："
                        f"{_rej_ens}")
            ens = _kept_ens
        # P（2026-10-23 多周期标签集成）：`ml.horizons` 长度 >1 时，把该轨该组
        # 各周期的模型分数做横截面 rank 平均（复用 predict_ensemble，与 A/B 评估
        # 同一套核）。成员不齐/文件缺失 → `horizon_model_paths` 返回 [] →
        # 自动回退下面的单模型/时序集成逻辑（安全降级，不会静默错秩）。
        # 注意：predict_ensemble 是**全局** rank-normalize，必须喂单决策日特征
        # 帧——ctx.features 正是单日，勿改成多日帧。
        if not ens:
            try:
                from aiq.ml.multi_horizon import horizon_model_paths

                def _mh_compat(_row, _h):
                    """多周期成员检查（2026-10-27 04:00，Codex 指令 A3）。

                    **每个周期用自己的期望 h**，不能把 h5 机械改成 h20 来过检查。
                    profile / regime / 用途 / dv / 契约 / 目标语义全部共用同一检查。
                    """
                    import copy as _cp
                    _c2 = _cp.deepcopy(ctx.cfg)
                    _c2["ml"] = dict(_c2.get("ml") or {})
                    _c2["ml"]["label_h"] = int(_h)
                    _v = str(_row.get("model_version") or "")
                    try:
                        _m = _json2.loads(_row.get("metrics_json") or "{}")
                    except Exception:  # noqa: BLE001
                        _m = {}
                    _ok, _why = model_compat(
                        _m, _c2, _cur_dv0,
                        allow_legacy={_v} if _v in _legacy else set())
                    _bad = list(_why)
                    if _is_eval_purpose(_v):
                        _bad.append("用途=eval")
                    if _row.get("profile") != _WANT_PROFILE:
                        _bad.append(f"profile={_row.get('profile')}≠{_WANT_PROFILE}")
                    if _row.get("regime") is not None:
                        _bad.append(f"regime={_row.get('regime')}≠None")
                    return (not _bad), _bad

                _hpaths = horizon_model_paths(
                    ctx.store, ctx.cfg, profile=ctx_profile(ctx), regime=None,
                    compat=_mh_compat)
            except Exception as _e:  # noqa: BLE001
                logger.warning("多周期模型解析失败（回退单模型）: %s", _e)
                _hpaths = []
            if len(_hpaths) >= 2:
                from aiq.ml.lgb_model import predict_ensemble
                try:
                    scores = predict_ensemble(_hpaths, ctx.features)
                    ctx.predictions = dict(zip(ctx.features["symbol"], scores))
                    logger.info("多周期集成：%d 个周期模型 rank 平均（轨=%s）",
                                len(_hpaths), ctx_profile(ctx))
                    ctx.prog("ML 推理", 25,
                             f"多周期集成预测完成（{len(_hpaths)} 个模型，"
                             f"{len(ctx.predictions)} 只）")
                    ctx.store.save_prediction(
                        [{"symbol": s, "date": d, "prob_buy": None,
                          "score": float(sc), "rank": 0}
                         for s, d, sc in zip(ctx.features["symbol"],
                                             ctx.features["date"], scores)],
                        model_version=ctx.model_version, ts=ctx.now.isoformat(),
                        profile=ctx_profile(ctx))
                    deep_n = int(ctx.cfg.get("llm", {}).get("deep_dive_top_n", 5))
                    _ordered = sorted(ctx.predictions.items(),
                                      key=lambda kv: kv[1], reverse=True)
                    ctx.top_ensured = [s for s, _ in _ordered[:deep_n]]
                    return          # 多周期命中即结束本阶段
                except Exception as _e:  # noqa: BLE001
                    logger.warning("多周期集成推理失败（回退单模型）: %s", _e)
        # P（2026-08-16 M2 自动时序集成）：显式列表为空时取最近 K 个同 regime
        # 注册模型 rank-平均——重训间 IC 0.055↔0.117 跳动属重训噪声，时序
        # 集成平滑之；同 regime 不足 2 个时保持单模型（含 bull/bear 缺失回退）
        _k_auto = int(ctx.cfg.get("ml", {}).get("auto_ensemble_k", 1) or 1)
        if not ens and _k_auto > 1:
            # 2026-10-26 复核 P1-4：**仅在启用牛熊子模型时**才按 regime 过滤。
            # 旧实现在 regime_models=false 时仍把 _rg 设为 bull/bear，而生产
            # 注册表只有 regime=NULL 的成员 → 牛熊日查不到成员（0 个）→
            # 静默退回单模型，三版本集成在牛熊日失效（与"关闭子模型"意图相反）。
            _regime_models_on = bool(
                (ctx.cfg.get("ml") or {}).get("regime_models", False))
            _rg = (_regime if (_regime_models_on and _regime in ("bull", "bear"))
                   else None)
            # 板块双轨：时序集成只能在同一轨内做（跨轨模型分数语义不同）
            _pf_col = has_column(ctx.store, "model_registry")
            # 2026-10-26 修复（Codex 选股模型专项复核 P1-1，**集成成员缺少约束**）：
            # 旧查询只按 kind/regime/profile/退役/训练时间取"最近 N 个"，不核验
            # 数据版本、标签周期、标签模式与用途 → 审计在内存注册表实测把
            # 「v1/20日部署 + v2/5日三屏障评估 + v2/20日部署」一起选进集成。
            # 修法：多取候选（LIMIT k*4），再按 metrics_json 逐条核验：
            #   - 排除 `_eval` 评估产物（不得混进部署集成）
            #   - data_version / label_h / label_mode 必须与当前配置一致
            # 字段缺失的旧模型（None）仍放行（向后兼容）。
            import json as _json
            _lim = max(int(_k_auto) * 4, 8)
            if _pf_col and ctx_profile(ctx) != LEGACY:
                _rows = ctx.store.query(
                    "SELECT model_version, metrics_json FROM model_registry "
                    "WHERE kind='lgb' AND regime IS ? AND profile IS ? "
                    "AND (status IS NULL OR status!='retired') "
                    "ORDER BY trained_at DESC LIMIT ?",
                    (_rg, ctx_profile(ctx), _lim))
            else:
                _rows = ctx.store.query(
                    "SELECT model_version, metrics_json FROM model_registry "
                    "WHERE kind='lgb' AND regime IS ? "
                    "AND (status IS NULL OR status!='retired') "
                    "ORDER BY trained_at DESC LIMIT ?", (_rg, _lim))
            _ml_cfg = (ctx.cfg.get("ml") or {})
            _cur_dv = registry.current_data_version()
            # 2026-10-27（Codex 验收 §二.1）：所有入口共用同一套检查，
            # 且**缺字段不再自动放行**；旧模型需在 ml.legacy_compat_models
            # 迁移清单里显式授权。
            # 2026-10-27：`_legacy` 已在函数开头统一解析（P0-1 ①：
            # 原先在此处赋值，而上面的分支先使用它 → UnboundLocalError → 检查失效）
            _legacy = _legacy
            _auto: list[str] = []
            _rejected: list[str] = []
            for _r in _rows:
                _v = str(_r["model_version"])
                if _v.endswith("_eval"):
                    _rejected.append(f"{_v}(评估产物)")
                    continue
                try:
                    _m = _json.loads(_r["metrics_json"] or "{}")
                except Exception:  # noqa: BLE001
                    _m = {}
                _ok_m, _why = model_compat(_m, ctx.cfg, _cur_dv,
                                           allow_legacy={_v} if _v in _legacy else set())
                if not _ok_m:
                    _rejected.append(f"{_v}({','.join(_why)})")
                    continue
                _auto.append(_v)
                if len(_auto) >= int(_k_auto):
                    break
            if _rejected:
                logger.info("自动集成已排除 %d 个口径不兼容成员: %s",
                            len(_rejected), ",".join(_rejected[:6]))
            if len(_auto) >= 2:
                ens = _auto
                logger.info("自动时序集成: regime=%s 取最近 %d 个模型 %s",
                            _rg or "全量", len(ens), ",".join(ens))
            else:
                # P1-6（2026-10-25 审查）：旧实现这里**静默**退回单模型——
                # 于是"注册表退役一修好、集成就悄悄失效"这种组合故障无人察觉。
                logger.warning(
                    "自动时序集成成员不足（regime=%s 需要≥2 实得 %d：%s）"
                    "→ 退回单模型。若刚改过注册表退役逻辑，先查这里。",
                    _rg or "全量", len(_auto), _auto or "[]")
        if ens:
            paths = []
            kept = []
            _dd = _Path(ctx.cfg["paths"]["data_dir"]) / "models"
            for _ver in ens:
                _row = ctx.store.query_one(
                    "SELECT path FROM model_registry WHERE model_version=? AND kind='lgb'",
                    (_ver,))
                _p = None
                if _row:
                    _p = registry.resolve_model_path(_row["path"],
                                                     ctx.cfg["paths"]["data_dir"])
                if not _p or not _Path(_p).exists():
                    _cand = _dd / f"lgb_{_ver}.joblib"
                    _p = str(_cand) if _cand.exists() else None
                if _p:
                    paths.append(_p)
                    kept.append(_ver)
                else:
                    # P（2026-08-12 ReviewPredictPath P2）：成员缺失显式告警
                    # （原静默跳过——集成组成悄悄变化）
                    logger.warning("ensemble 成员 %s 文件缺失，已跳过（集成降级）", _ver)
            if len(paths) >= 1:
                from aiq.ml.lgb_model import predict_ensemble
                # P（2026-08-21 IC 加权集成 M3）：ml.ensemble_weighting=ic 时按各成员
                # 近期已实现 OOS 截面 rank IC 正向加权（registry.recent_ic_weights）。
                # 任何异常/历史不足/成员文件缺失错位 → 回退等权，绝不崩周期。
                _weights = None
                _wmode = str(ctx.cfg.get("ml", {}).get("ensemble_weighting",
                                                       "equal") or "equal")
                if _wmode == "ic" and len(paths) >= 2:
                    try:
                        from aiq.ml.registry import recent_ic_weights
                        _wmap = recent_ic_weights(ctx.store, kept)
                        if len(_wmap) == len(kept):
                            _weights = [float(_wmap[_v]) for _v in kept]
                            logger.info("IC 加权集成: %s",
                                        {v: round(w, 3)
                                         for v, w in zip(kept, _weights)})
                        else:
                            logger.warning("IC 加权：仅 %d/%d 成员有足够预测历史，回退等权",
                                           len(_wmap), len(kept))
                    except Exception as _e:  # noqa: BLE001
                        logger.warning("IC 权重计算失败，回退等权: %s", _e)
                scores = predict_ensemble(paths, ctx.features, weights=_weights)
            else:
                raise CycleFatal(f"ensemble 配置 {ens} 无法解析任何模型文件")
        else:
            try:
                scores = lgb_predict(model_path, ctx.features)
            except Exception as e:  # noqa: BLE001
                raise CycleFatal(f"ML 推理失败（模型文件损坏/列缺失）: {e}") from e
        # P（2026-08-08）：动量加成（f_momentum_20_60 blend）移到 AggregateStage
        # （regime 在该阶段才检测，权重需按 regime 取值）；此处保持纯模型分，
        # raw_score 语义不变（绝对守卫依赖它）。
        ctx.predictions = dict(zip(ctx.features["symbol"], scores))
        if ens:
            ctx.prog("ML 推理", 25,
                     f"集成预测完成（{len(paths)} 模型，{len(ctx.predictions)} 只）")
        else:
            ctx.prog("ML 推理", 25, f"LightGBM 预测完成（{len(ctx.predictions)} 只）")
        # 预测落库（记录真实模型版本，可追溯）
        ctx.store.save_prediction(
            [{"symbol": s, "date": d, "prob_buy": None,
              "score": float(sc), "rank": 0}
             for s, d, sc in zip(ctx.features["symbol"],
                                 ctx.features["date"], scores)],
            model_version=ctx.model_version, ts=ctx.now.isoformat(),
            profile=ctx_profile(ctx))
        # P（2026-08-07 HuntPipeline #4）：top_ensured 接线——AgentStage 的
        # 深度池（完整 5 角色链）依赖 ctx.top_ensured 但此前从未赋值（恒空，
        # deep_dive_top_n 配置静默失效）。预测分 top-N 作为候选排序的近似
        # （聚合最终排序在 AgentStage 之后），供深度裁定池使用。
        deep_n = int(ctx.cfg.get("llm", {}).get("deep_dive_top_n", 5))
        ordered = sorted(ctx.predictions.items(), key=lambda kv: kv[1], reverse=True)
        ctx.top_ensured = [s for s, _ in ordered[:deep_n]]


# ---------------------------------------------------------------------------
# 6. LLM 候选池 + 新闻情绪（预算熔断 + 缓存复用）
# ---------------------------------------------------------------------------
