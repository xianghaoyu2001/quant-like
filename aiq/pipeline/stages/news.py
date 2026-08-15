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

from aiq.pipeline.stages._shared import CycleContext, Stage

logger = logging.getLogger(__name__)

# 单实例运行：跨进程锁在 run_cycle 薄壳中处理（_acquire_cycle_lock）
_stage_thread_lock = threading.Lock()

_SHALLOW_SYSTEM = ("你是A股组合经理。基于新闻情绪与公开信息快速裁定："
                   "输出严格 JSON {\"action\": \"buy\"|\"hold\"|\"sell\", "
                   "\"conviction\": <float 0到1>, \"reasoning\": \"<一句话中文理由>\"}。"
                   "只输出 JSON。")


class NewsStage(Stage):
    name = "新闻情绪"

    def run(self, ctx: CycleContext) -> None:
        sig = ctx.cfg.get("signals", {})
        # P（2026-08-04 第一性原理重写）：候选池 = ML 排名单一来源——删除
        # ensure_top_k/recs_proto 预聚合（LLM 池=买入池三层耦合，任一层退化
        # 归零整条链，审计 SignalPipeline R5）。池仅用于新闻情绪打分覆盖。
        top_n = int(ctx.cfg["llm"]["analysis_top_n"])
        pool = [s for s, _ in sorted(ctx.predictions.items(),
                                     key=lambda kv: (kv[1], kv[0]), reverse=True)][:top_n]
        holdings = {p["symbol"] for p in ctx.store.query("SELECT symbol FROM paper_position")}
        ctx.holdings = holdings
        pool = list(dict.fromkeys(pool + sorted(holdings)))
        cap = ctx.cfg["universe"]["top_n_candidates"] + len(holdings)
        if len(pool) > cap:
            pool = pool[:cap]
        ctx.llm_pool = pool  # type: ignore[attr-defined]

        if not ctx.cfg["llm"].get("enabled", True):
            ctx.llm_available = False
            ctx.llm_degraded_reason = "llm.enabled=false"
            return
        # P1 预算熔断：当日 LLM 花费超预算 → 跳过新闻与智能体（降级纯 ML）
        if over_budget(ctx.cfg, ctx.store):
            ctx.llm_available = False
            ctx.llm_degraded_reason = "当日 LLM 预算已用尽"
            logger.warning("[%s] %s，降级纯 ML", ctx.cycle_id, ctx.llm_degraded_reason)
            return
        try:
            client = DeepSeekClient(ctx.cfg["llm"]["base_url"], ctx.cfg["llm"]["model"],
                                    thinking_mode=ctx.cfg["llm"]["thinking_mode"],
                                    timeout_s=ctx.cfg["llm"]["timeout_s"],
                                    max_retries=ctx.cfg["llm"]["max_retries"])
            ctx.llm_client = client
            tracker = make_tracker(ctx.cfg, ctx.store)
            client.usage_hook = tracker.hook
            # 新闻（as-of 过滤后）+ 情绪 —— 抓取并行（网络 IO 为主）
            concurrency = int(ctx.cfg["llm"].get("agent_concurrency", 3))
            news_rows: list[dict] = []
            with ThreadPoolExecutor(max_workers=concurrency) as ex:
                futures = {sym: ex.submit(run_with_deadline,
                                          lambda s=sym: ctx.provider.news(s), 15,
                                          default=None, desc=f"新闻 {sym}")
                           for sym in pool}
                for sym in pool:
                    try:
                        ndf = futures[sym].result(timeout=30)
                        if ndf is not None and not ndf.empty:
                            news_rows.extend(ndf.to_dict("records"))
                    except Exception as e:  # noqa: BLE001
                        logger.warning("新闻获取失败 %s: %s", sym, e)
            ctx.store.upsert_news(news_rows)
            news_view = ctx.view.news(pool) if ctx.view is not None else pd.DataFrame()
            if not news_view.empty:
                # 先读缓存（任一版本最近结果），未命中的新闻才调 LLM
                cached: dict[int, dict] = {}
                news_ids = [int(v) for v in news_view["news_id"].tolist()]
                try:
                    cached = ctx.store.load_sentiment(news_ids)
                except Exception as _e:  # noqa: BLE001
                    logger.warning("情绪缓存读取失败，回退全量打分: %s", _e)
                cached_ids = set(int(k) for k in cached)
                to_score = news_view[~news_view["news_id"].isin(cached_ids)]
                fresh: dict[int, dict] = {}
                if not to_score.empty:
                    fresh = score_news_sentiment(client, to_score,
                                                 concurrency=concurrency)
                    try:
                        sent_version = registry.gen_version("sent")
                        ctx.store.upsert_sentiment([
                            {"news_id": nid, "model_version": sent_version,
                             "label": d.get("label"), "score": d.get("score"),
                             "reason": d.get("reason")}
                            for nid, d in fresh.items()])
                    except Exception as _e:  # noqa: BLE001
                        logger.warning("情绪落库失败（不影响周期）: %s", _e)
                sentiment = {**cached, **fresh}
                for sym in pool:
                    agg = aggregate_symbol_score(sentiment, news_view, sym)
                    if agg:
                        ctx.news_scores[sym] = agg[0]
        except Exception as e:  # noqa: BLE001
            ctx.llm_available = False
            ctx.llm_degraded_reason = f"新闻情绪阶段失败: {e}"
            logger.warning("新闻情绪阶段失败，降级纯 ML: %s", e)
        ctx.prog("LLM", 30, "新闻情绪抓取完成" if ctx.news_scores else "新闻情绪不可用")


