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

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import numpy as np
import pandas as pd

from aiq.backtest.broker import BarInfo, round_buy_qty
from aiq.common import calendar as _calendar
from aiq.common.constants import price_limit_ratio
from aiq.common.net import run_with_deadline
from aiq.common.timezone import now as now_cn
from aiq.config import load_config
from aiq.data.events import load_events_asof
from aiq.data.industry import load_industry_map
from aiq.data.point_in_time import PointInTimeView
from aiq.data.provider import DataProvider
from aiq.data.sqlite_store import SqliteStore
from aiq.data.universe import build_universe
from aiq.features.pipeline import load_sentiment_by_date, compute_features
from aiq.llm.agents_bridge import AnalysisContext, get_agent_port
from aiq.llm.agents_local import _fmt_ctx
from aiq.llm.cost import make_tracker, over_budget
from aiq.llm.deepseek_client import DeepSeekClient
from aiq.llm.sentiment import aggregate_symbol_score, score_news_sentiment
from aiq.ml import registry
from aiq.ml.lgb_model import predict as lgb_predict
from aiq.notify.weixin_channel import WeixinChannel
from aiq.paper.account import PaperAccount
from aiq.paper.live import execute_recommendations
from aiq.pipeline.auto import is_paused, resolve_intraday_times
from aiq.signals.decision import build_decision_chain
from aiq.signals.regime import regime_params
from aiq.signals.risk_rules import (apply_risk_rules, enforce_portfolio_caps,
                                    holding_risk_sell, holdings_rebalance_sell)

from aiq.pipeline.stages._shared import Stage

logger = logging.getLogger(__name__)

# 单实例运行：跨进程锁在 run_cycle 薄壳中处理（_acquire_cycle_lock）
_stage_thread_lock = threading.Lock()

class MlStage(Stage):
    name = "ML 推理"

    def run(self, ctx: CycleContext) -> None:
        latest = ctx.store.latest_model("lgb")
        model_path = None
        if latest:
            model_path = registry.resolve_model_path(latest["path"],
                                                     ctx.cfg["paths"]["data_dir"])
            ctx.model_version = latest["model_version"]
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
        if ens:
            paths = []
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
                else:
                    # P（2026-08-12 ReviewPredictPath P2）：成员缺失显式告警
                    # （原静默跳过——集成组成悄悄变化）
                    logger.warning("ensemble 成员 %s 文件缺失，已跳过（集成降级）", _ver)
            if len(paths) >= 1:
                from aiq.ml.lgb_model import predict_ensemble
                scores = predict_ensemble(paths, ctx.features)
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
            model_version=ctx.model_version, ts=ctx.now.isoformat())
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
