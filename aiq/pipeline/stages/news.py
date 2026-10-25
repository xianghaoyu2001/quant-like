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
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from aiq.common.net import run_with_deadline
from aiq.llm.cost import make_tracker, over_budget
from aiq.llm.deepseek_client import DeepSeekClient
from aiq.llm.sentiment import aggregate_symbol_score, score_news_sentiment
from aiq.ml import registry
from aiq.pipeline.stages._shared import CycleContext, Stage

logger = logging.getLogger(__name__)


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

        # P0-3（2026-10-25 审查，已复核·证实）：**新闻抓取与 LLM 解耦**。
        # 抓取是纯网络 I/O（东财/新浪公告），不花 LLM 一分钱，却是
        # 「立案调查等关键词硬过滤」与「新闻情绪强利空卖出」的**唯一数据来源**。
        # 旧实现把抓取放在 `if not llm.enabled: return` 之后 → 关掉 LLM 后新闻表
        # 停在 2026-09-29，两道防线同时静默失效 26 天。
        concurrency = int(ctx.cfg["llm"].get("agent_concurrency", 3))
        try:
            _news_rows: list[dict] = []
            with ThreadPoolExecutor(max_workers=concurrency) as ex:
                futures = {sym: ex.submit(run_with_deadline,
                                          lambda s=sym: ctx.provider.news(s), 15,
                                          default=None, desc=f"新闻 {sym}")
                           for sym in pool}
                for sym in pool:
                    try:
                        ndf = futures[sym].result(timeout=30)
                        if ndf is not None and not ndf.empty:
                            _news_rows.extend(ndf.to_dict("records"))
                    except Exception as e:  # noqa: BLE001
                        logger.warning("新闻获取失败 %s: %s", sym, e)
            if _news_rows:
                ctx.store.upsert_news(_news_rows)
                logger.info("[%s] 新闻抓取入库 %d 条（不依赖 LLM）",
                            ctx.cycle_id, len(_news_rows))
        except Exception as e:  # noqa: BLE001
            logger.warning("新闻抓取阶段失败（不影响周期）: %s", e)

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
            # P1-9：账号级探活（1 token）。401/402/403 立刻熔断本轮，
            # 而不是让 200~600 次注定失败的调用把周期拖到 25 分钟。
            from aiq.llm.deepseek_client import LLMUnavailable

            try:
                client.probe()
            except LLMUnavailable as _pe:
                ctx.llm_available = False
                ctx.llm_client = None
                ctx.llm_degraded_reason = f"LLM 账号不可用（已熔断）: {_pe}"
                logger.warning("[%s] %s → 本轮降级纯 ML，不再发起情绪/智能体调用",
                               ctx.cycle_id, ctx.llm_degraded_reason)
                return
            ctx.llm_client = client
            tracker = make_tracker(ctx.cfg, ctx.store)
            client.usage_hook = tracker.hook
            # 新闻已在 LLM 检查之前抓取并入库（P0-3）；这里只做情绪打分。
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
                if not fresh and len(to_score) >= 5:
                    # P1-9 配套可观测性：整批全失败时不要静默（旧实现在这里只有
                    # 逐 symbol 的 WARNING，26 天没人发现）。
                    logger.warning("[%s] 情绪打分整批失败：%d 条待打全部未返回"
                                   "（查 LLM 状态；下一轮会先探活）",
                                   ctx.cycle_id, len(to_score))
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


