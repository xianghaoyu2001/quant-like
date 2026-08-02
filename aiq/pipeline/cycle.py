"""30 分钟周期编排 —— 端到端主循环。

交易时段内由调度器触发。任何一步失败都不阻塞整体（降级+cycle_log 记录）。
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd

from aiq.common import calendar as _calendar
from aiq.common.net import run_with_deadline, set_network_guard
from aiq.common.timezone import now as now_cn
from aiq.pipeline.auto import is_paused, resolve_intraday_times
from aiq.config import load_config
from aiq.data.point_in_time import PointInTimeView
from aiq.data.provider import DataProvider
from aiq.data.sqlite_store import SqliteStore
from aiq.data.universe import build_universe
from aiq.features.pipeline import _load_sentiment_by_date, compute_features
from aiq.llm.agents_bridge import AnalysisContext, get_agent_port
from aiq.llm.deepseek_client import DeepSeekClient
from aiq.llm.sentiment import aggregate_symbol_score, score_news_sentiment
from aiq.ml import registry
from aiq.notify.weixin_channel import WeixinChannel
from aiq.paper.account import PaperAccount
from aiq.paper.live import execute_recommendations
from aiq.signals.aggregator import combine

logger = logging.getLogger(__name__)


def _store(cfg: dict) -> SqliteStore:
    from pathlib import Path
    return SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])


# ---- 周期重叠锁（H3 audit：调度器作业 + 面板 force + 手动命令可并发，重复周期污染数据）----
# 线程级锁：防同一进程内并发（面板 force 线程、手动命令）。进程级锁：防多进程并发
# （双调度器实例）。两者结合才能完全防重叠。
_cycle_thread_lock = threading.Lock()


def _pid_alive(pid: int) -> bool:
    """进程存活检查。Windows 上 os.kill(pid, 0) 会把 0 当 CTRL_C_EVENT 发给
    同控制台进程组（对自己调用直接 KeyboardInterrupt），必须用 OpenProcess。"""
    if os.name == "nt":
        import ctypes
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not h:
            return False
        ctypes.windll.kernel32.CloseHandle(h)
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _acquire_cycle_lock(cfg: dict) -> bool:
    """获取周期执行锁（进程级文件锁 + 线程级锁）。已持有则返回 False。"""
    if not _cycle_thread_lock.acquire(blocking=False):
        logger.warning("已有周期在本进程运行中（线程锁），跳过本次")
        return False
    lock_path = Path(cfg["paths"]["data_dir"]) / "cycle.lock"
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        if lock_path.exists():
            pid = int(lock_path.read_text().strip() or "0")
            if pid != os.getpid() and _pid_alive(pid):
                logger.warning("已有周期在进程 %d 运行中（文件锁），跳过本次", pid)
                _cycle_thread_lock.release()
                return False
        lock_path.write_text(str(os.getpid()))
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("周期锁检查失败（继续执行）: %s", e)
        _cycle_thread_lock.release()
        return True  # 锁失败不阻塞（保守：宁可并发也不中断周期）


def _release_cycle_lock(cfg: dict) -> None:
    try:
        lock_path = Path(cfg["paths"]["data_dir"]) / "cycle.lock"
        if lock_path.exists() and lock_path.read_text().strip() == str(os.getpid()):
            lock_path.unlink(missing_ok=True)
    except Exception:  # noqa: BLE001
        pass
    finally:
        _cycle_thread_lock.release()


_SHALLOW_SYSTEM = ("你是A股组合经理。基于 ML 评分与新闻情绪快速裁定："
                   "输出严格 JSON {\"action\": \"buy\"|\"hold\"|\"sell\", "
                   "\"conviction\": <float 0到1>, \"reasoning\": \"<一句话中文理由>\"}。"
                   "只输出 JSON。")


def _shallow_verdict(client, symbol: str, ml_score, news_score) -> dict:
    """浅层裁定（P2-6）：单次组合经理调用，供非深度池股票（省钱）。

    与 5 角色链输出同构（action/conviction/reasoning），聚合层无感。
    """
    ml_txt = f"{ml_score:.2f}" if ml_score is not None else "无"
    verdict = client.complete_json(
        _SHALLOW_SYSTEM,
        f"股票 {symbol}：ML评分 {ml_txt}（0~1 越高越看多）；"
        f"新闻情绪 {news_score if news_score is not None else '无'}（-1 利空 ~ +1 利好）。"
        f"给出动作与确信度。")
    action = str(verdict.get("action", "hold"))
    if action not in ("buy", "hold", "sell"):
        action = "hold"
    try:
        conv = float(verdict.get("conviction", 0.5))
    except (TypeError, ValueError):
        conv = 0.5
    conv = min(1.0, max(0.0, conv))
    return {"action": action, "conviction": conv,
            "reasoning": str(verdict.get("reasoning", ""))[:120], "agent_notes": {}}


def _latest_model_path(store: SqliteStore) -> str | None:
    m = store.latest_model("lgb")
    if not m:
        return None
    return registry.resolve_model_path(m["path"], load_config()["paths"]["data_dir"])


def _rl_advise(cfg: dict, store: SqliteStore, recs: list[dict],
               snapshot: pd.DataFrame) -> dict[str, float]:
    """RL 仓位建议：真正用 PPO 模型预测目标权重（与 PortfolioEnv 的 obs/动作协议一致）。

    obs = [当前权重(现金+候选股 n+1), 候选股评分(n), 市场因子(1)]；
    动作 = 各候选目标权重（经 softmax 压缩）；输出 target_qty 调仓建议。
    无模型或加载失败返回空（rl_weight 记 0，不阻塞周期）。
    """
    model_dir = Path(cfg["paths"]["data_dir"]) / "models"
    if not cfg["rl"].get("enabled", True):
        return {}  # rl.enabled=False 时彻底关闭 RL 建议（Codex P1 修复）
    zips = sorted(model_dir.glob("ppo_*.zip")) if model_dir.exists() else []
    if not zips:
        return {}
    try:
        import numpy as np
        from stable_baselines3 import PPO
        model = PPO.load(str(zips[-1]))
    except Exception as e:  # noqa: BLE001
        logger.warning("RL 模型加载失败，跳过仓位建议: %s", e)
        return {}
    try:
        prices = {str(r["symbol"]).zfill(6): float(r["price"]) for _, r in snapshot.iterrows()
                  if pd.notna(r.get("price"))}
        total = float(cfg["paper"]["initial_capital"])
        # 候选 = 最终分前 n 名（n 与训练一致，模型训练时固定）
        n = int(model.observation_space.shape[0]) // 2 - 1   # obs=(n+1)+n+1
        top = [r for r in sorted(recs, key=lambda x: x["final_score"], reverse=True)][:n]
        if len(top) < 2:
            return {}
        syms = [r["symbol"] for r in top]
        # 当前权重（含现金）
        paper_rows = store.query("SELECT symbol, qty, avg_cost FROM paper_position")
        hold_val = {p["symbol"]: int(p["qty"]) * prices.get(p["symbol"], float(p["avg_cost"]))
                    for p in paper_rows}
        cash = max(0.0, total - sum(hold_val.values()))
        w_cur = np.zeros(n + 1, dtype=np.float32)
        w_cur[0] = cash / total
        for i, s in enumerate(syms):
            w_cur[i + 1] = hold_val.get(s, 0.0) / total
        # 评分（0~1 归一化）+ 市场因子（全市场平均涨跌%）
        sc = np.array([max(0.0, min(1.0, r.get("ml_score") or 0.0)) for r in top],
                      dtype=np.float32)
        # 与训练一致：market 因子 = 全市场平均日收益（小数）。change_pct 是百分比（1.5=1.5%）
        chg = [float(r.get("change_pct") or 0.0) for _, r in snapshot.iterrows()
               if pd.notna(r.get("change_pct"))]
        mkt = np.array([(np.mean(chg) if chg else 0.0) / 100.0], dtype=np.float32)
        obs = np.concatenate([w_cur, sc, mkt]).astype(np.float32)
        action, _ = model.predict(obs, deterministic=True)
        # 与 env.step 相同的 softmax 解码 → 目标权重
        max_w = float(cfg["rl"]["max_weight"])
        from aiq.rl.position_adjust import decode_target_weights
        w_new = decode_target_weights(action, len(syms), max_w)
        target_w = {s: float(w_new[i + 1]) for i, s in enumerate(syms)}
        cur_w = {s: float(w_cur[i + 1]) for i, s in enumerate(syms)}
        from aiq.rl.position_adjust import advise
        adjusts = advise(target_w, cur_w, prices, total,
                         adjust_threshold=cfg["rl"]["adjust_threshold"])
        return {a["symbol"]: a["delta_weight"] for a in adjusts}
    except Exception as e:  # noqa: BLE001
        logger.warning("RL 仓位建议失败: %s", e)
        return {}


def _write_progress(cfg: dict, cycle_id: str, phase: str, pct: int, msg: str,
                    status: str = "running", error: str | None = None) -> None:
    """周期进度写 data_dir/cycle_progress.json（面板监控/卡死检测用，原子写）。"""
    from aiq.pipeline.progress import write_progress as _wp
    _wp(cfg, "cycle", phase, pct, msg, status=status, error=error, run_id=cycle_id)


def _holding_risk_sell(recs: list[dict], holdings: set[str],
                       threshold: float = 0.25) -> list[dict]:
    """持仓风控：ML 相对分垫底的持仓股强制给卖出建议。

    连续下跌的持仓股可能因 LLM 观望裁定 + 中性新闻而卖不出
    （final > 卖出阈值），此处用池内相对分兜底（ML 分 = rank_normalize 0-1）。
    注：一字跌停/停牌为市场物理限制，算法仅保证持续给信号。
    """
    out = list(recs)
    for r in out:
        if r["symbol"] in holdings and r["action"] != "sell":
            ml = r.get("ml_score")
            if ml is not None and ml < threshold:
                r["action"] = "sell"
                r["confidence"] = min(r.get("confidence", 0.0), 0.3)
                r["reasons"].append(f"持仓风控：ML 分 {ml:.2f} 垫底")
    return out


def run_cycle(now: datetime | None = None, dry_run: bool = False, force: bool = False) -> dict:
    """执行一个完整周期，返回摘要 dict。dry_run 不推送、不模拟成交；force 跳过时段校验。"""
    t0 = time.time()
    now = now or now_cn()
    cfg = load_config()
    cycle_id = registry.gen_cycle_id()
    store = _store(cfg)
    provider = DataProvider()
    # 进度回调（面板/调度器监控共用）
    def prog(phase: str, pct: int, msg: str, status: str = "running", error: str | None = None):
        _write_progress(cfg, cycle_id, phase, pct, msg, status, error)
    # 网络兜底：DNS 挂死（getaddrinfo 无超时）用线程隔离，其余 socket 超时 20s
    set_network_guard(20.0)

    # 1. 交易日/时段/暂停校验
    if not _calendar.is_trade_date(now.date()):
        logger.info("非交易日，跳过")
        prog("校验", 100, "非交易日，周期跳过", status="skipped")
        return {"status": "skip_non_trading", "cycle_id": cycle_id}
    if is_paused(store):
        logger.info("程序已暂停，跳过")
        prog("校验", 100, "程序已暂停，周期跳过", status="skipped")
        return {"status": "paused", "cycle_id": cycle_id}
    # 闸门用解析后的周期时间（显式 intraday_times 或按间隔自动生成），与调度器一致
    scheduled_times = resolve_intraday_times(cfg)
    if now.time().strftime("%H:%M") not in scheduled_times and not dry_run and not force:
        logger.info("非主周期时间，跳过")
        prog("校验", 100, "非主周期时间，跳过", status="skipped")
        return {"status": "skip_off_schedule", "cycle_id": cycle_id}

    # 周期重叠锁：获取失败说明有周期在跑，直接跳过（防重复信号/模拟成交/推送）
    if not _acquire_cycle_lock(cfg):
        prog("校验", 100, "已有周期在运行，本次跳过", status="skipped")
        return {"status": "skip_overlap", "cycle_id": cycle_id}

    n_universe = n_recs = 0
    try:
        # 2. 快照
        snapshot = run_with_deadline(provider.spot_snapshot, 90,
                                     default=None, desc="行情快照")
        if snapshot is None or snapshot.empty:
            raise RuntimeError("快照为空")
        store.upsert_snapshot(snapshot.to_dict("records"), now.isoformat())
        prog("行情", 5, f"快照完成（{len(snapshot)} 条）")

        # 3. 股票池
        universe = build_universe(snapshot, cfg)
        if not universe:
            raise RuntimeError("股票池为空")
        n_universe = len(universe)
        logger.info("[%s] 股票池 %d 只", cycle_id, n_universe)
        prog("股票池", 8, f"股票池 {n_universe} 只")

        # 4. 特征（as-of 视图）
        view = PointInTimeView(store, now, registry.current_data_version(),
                               intraday_snapshot=snapshot)
        feature_version = registry.gen_feature_version()
        sentiment = _load_sentiment_by_date(store)
        from aiq.data.industry import load_industry_map
        features = compute_features(now, view, universe, feature_version,
                                    sentiment_by_date=sentiment,
                                    industry_map=load_industry_map(store))
        prog("特征", 15, f"特征计算完成（{len(features)} 行）")

        # 5. ML 推理
        from aiq.ml.lgb_model import predict as lgb_predict
        model_path = _latest_model_path(store)
        # 用 registry 的规范 model_version（如 lgb_20260801_023626），
        # 不能用 Path(model_path).stem（文件是 lgb_lgb_...joblib 双前缀 → IC 监控/版本追溯失效，audit HIGH）
        _latest_m = store.latest_model("lgb")
        model_version = _latest_m["model_version"] if _latest_m else "none"
        if model_path is None and _latest_m:
            model_path = registry.resolve_model_path(_latest_m["path"], cfg["paths"]["data_dir"])
        predictions: dict[str, float] = {}
        if model_path and not features.empty:
            scores = lgb_predict(model_path, features)
            predictions = dict(zip(features["symbol"], scores))
            prog("ML 推理", 25, f"LightGBM 预测完成（{len(predictions)} 只）")
            # 预测落库（记录真实模型版本，可追溯）
            store.save_prediction([{"symbol": s, "date": d, "prob_buy": None,
                                    "score": float(sc), "rank": 0}
                                   for s, d, sc in zip(features["symbol"], features["date"], scores)],
                                  model_version=model_version, ts=now.isoformat())

        # 6-8. LLM（候选池 + 持仓；可整体关闭）
        prog("LLM", 30, "新闻情绪抓取中...")
        news_scores: dict[str, float] = {}
        agent_verdicts: dict[str, dict] = {}
        client: DeepSeekClient | None = None
        top_n = cfg["llm"]["analysis_top_n"]
        sig = cfg.get("signals", {})  # 信号聚合参数（P3-2 配置化）
        w_ml = float(sig.get("w_ml", 0.45))
        w_news = float(sig.get("w_news", 0.30))
        w_agent = float(sig.get("w_agent", 0.25))
        buy_thr = float(sig.get("buy_threshold", 0.65))
        sell_thr = float(sig.get("sell_threshold", 0.35))
        # ML 分按板块分别归一化（与训练 date+board 分组一致，Codex P1）
        def _board(sym: str) -> str:
            if sym.startswith(("688", "689")):
                return "688"
            if sym.startswith(("300", "301", "302")):
                return "300"
            return "main"
        board_map = {s: _board(s) for s in predictions}
        from aiq.signals.aggregator import combine as _combine, rank_normalize
        # 预聚合（无 LLM 信息）拿到最终分排名：确保"最终分前 N 名"一定进 LLM 池。
        # 否则模型退化（全市场近同分）时池子按 tie-break 乱取，显示 top 信号会缺 LLM 分。
        recs_proto = _combine(predictions, {}, {}, w_ml=w_ml, w_news=w_news,
                              w_agent=w_agent, buy_threshold=buy_thr,
                              board_map=board_map)
        ensure_k = int(cfg["llm"].get("ensure_top_k", 5))
        top_ensured = [r["symbol"] for r in recs_proto[:ensure_k]]
        # 并列分用 symbol 做确定性 tie-break（模型弱区分度时结果稳定可复现）
        pool = [s for s, _ in sorted(predictions.items(),
                                     key=lambda kv: (kv[1], kv[0]), reverse=True)][:top_n]
        holdings = {p["symbol"] for p in store.query("SELECT symbol FROM paper_position")}
        # 强制分保证在前，再补 ML 池与持仓，最后封顶：池总量不超 top_n_candidates+持仓，
        # 但"最终分前 ensure_k 名"与"全部持仓"无论如何不被截断——
        # 持仓股必须有 LLM 裁定，否则失去卖出触发器（codex 审查 P1-2）
        pool = list(dict.fromkeys(top_ensured + pool + sorted(holdings)))
        cap = cfg["universe"]["top_n_candidates"] + len(holdings)
        if len(pool) > cap:
            keep = list(dict.fromkeys(top_ensured + sorted(holdings)))
            cut = [s for s in pool if s not in keep]
            pool = keep + cut[:max(0, cap - len(keep))]
        if cfg["llm"].get("enabled", True):
            try:
                client = DeepSeekClient(cfg["llm"]["base_url"], cfg["llm"]["model"],
                                        thinking_mode=cfg["llm"]["thinking_mode"],
                                        timeout_s=cfg["llm"]["timeout_s"],
                                        max_retries=cfg["llm"]["max_retries"])
                # 新闻（as-of 过滤后）+ 情绪 —— 抓取并行（网络 IO 为主）
                concurrency = int(cfg["llm"].get("agent_concurrency", 3))
                news_rows: list[dict] = []
                with ThreadPoolExecutor(max_workers=concurrency) as ex:
                    futures = {sym: ex.submit(run_with_deadline,
                                              lambda s=sym: provider.news(s), 15,
                                              default=None, desc=f"新闻 {sym}")
                               for sym in pool}
                    for sym in pool:
                        try:
                            ndf = futures[sym].result(timeout=30)
                            if ndf is not None and not ndf.empty:
                                news_rows.extend(ndf.to_dict("records"))
                        except Exception as e:  # noqa: BLE001
                            logger.warning("新闻获取失败 %s: %s", sym, e)
                store.upsert_news(news_rows)
                news_view = view.news(pool)
                if not news_view.empty:
                    # 先读缓存（任一版本最近结果），未命中的新闻才调 LLM（避免每周期重复烧）
                    cached: dict[int, dict] = {}
                    news_ids = [int(v) for v in news_view["news_id"].tolist()]
                    try:
                        cached = store.load_sentiment(news_ids)
                    except Exception as _e:  # noqa: BLE001
                        logger.warning("情绪缓存读取失败，回退全量打分: %s", _e)
                    cached_ids = set(int(k) for k in cached)
                    to_score = news_view[~news_view["news_id"].isin(cached_ids)]
                    fresh: dict[int, dict] = {}
                    if not to_score.empty:
                        fresh = score_news_sentiment(client, to_score,
                                                     concurrency=concurrency)
                        # 落库新打分（回测复用，不重复烧 LLM）
                        try:
                            from aiq.ml import registry as _reg
                            sent_version = _reg.gen_version("sent")
                            store.upsert_sentiment([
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
                            news_scores[sym] = agg[0]
                # 多智能体分析（传给智能体的 ML 分用百分位归一化 0-1，提示词阈值才有意义）
                pred_rank = rank_normalize(predictions)
                port = get_agent_port(client)
                # 缓存复用：同决策日已裁定过的股票直接读库，跳过 LLM 调用（当日多轮/回放省时省钱；
                # 裁定以决策日为准，agent_verdict.ts=决策时刻，substr 取日期避免时区转换偏差）。
                reused_rows: list[dict] = []
                try:
                    reused_rows = store.query(
                        "SELECT symbol, action, conviction, reasoning, analyst_note, "
                        "researcher_note, trader_note, risk_note FROM agent_verdict "
                        "WHERE substr(ts,1,10)=?", (now.date().isoformat(),))
                except Exception as _e:  # noqa: BLE001
                    logger.warning("智能体裁定缓存读取失败（降级全量分析）: %s", _e)
                reused = {r["symbol"]: r for r in reused_rows}
                # 并行执行：DeepSeek 思考调用单次 30-90s，串行 20 只需 1h+，
                # 并发 worker 各自带 240s deadline（线程安全：共享只读 client/数据）
                by_symbol: dict[str, dict] = {}
                fresh_pool = [sym for sym in pool if sym not in reused]
                # 成本分级（P2-6）：深度池（最终分前 deep_dive_top_n + 持仓）走完整 5 角色链，
                # 浅层池只做单次组合经理裁定（输出同构，聚合层无感）
                deep_n = int(cfg["llm"].get("deep_dive_top_n", 5))
                deep_pool = [s for s in fresh_pool
                             if s in holdings or s in top_ensured[:deep_n]]
                shallow_pool = [s for s in fresh_pool if s not in deep_pool]
                if shallow_pool:
                    for sym in shallow_pool:
                        try:
                            verdict = _shallow_verdict(client, sym,
                                                       pred_rank.get(sym),
                                                       news_scores.get(sym))
                        except Exception as e:  # noqa: BLE001
                            logger.warning("浅层裁定失败 %s: %s", sym, e)
                            continue
                        by_symbol[sym] = verdict
                if deep_pool:
                    with ThreadPoolExecutor(max_workers=concurrency) as ex:
                        futures = {}
                        for rank, sym in enumerate(deep_pool):
                            ctx = AnalysisContext(symbol=sym,
                                                  bars=view.bars(sym),
                                                  news=view.news([sym]),
                                                  fundamentals=view.fundamentals(sym),
                                                  ml_score=pred_rank.get(sym),
                                                  news_score=news_scores.get(sym),
                                                  extra={"pool_rank": rank + 1})
                            futures[sym] = ex.submit(run_with_deadline,
                                                     lambda c=ctx: port.run(c), 240,
                                                     default=None, desc=f"智能体 {sym}")
                        _done = 0
                        _total = len(deep_pool)
                        for sym in deep_pool:
                            try:
                                verdict = futures[sym].result(timeout=300)
                            except Exception as e:  # noqa: BLE001
                                logger.warning("agent 分析失败 %s: %s", sym, e)
                                continue
                            if verdict is None:
                                continue
                            _done += 1
                            prog("LLM", 45 + int(30 * _done / max(_total, 1)),
                                 f"多智能体辩论 {_done}/{_total}")
                            by_symbol[sym] = {"action": verdict.action,
                                              "conviction": verdict.conviction,
                                              "reasoning": verdict.reasoning,
                                              "agent_notes": verdict.agent_notes or {}}
                verdict_rows: list[dict] = []
                for sym in pool:
                    rv = reused.get(sym)
                    if rv is not None:
                        # 缓存命中：复制到本周期，保证每周期 agent_verdict 完整可查
                        verdict_rows.append({
                            "cycle_id": cycle_id, "ts": now.isoformat(),
                            "symbol": sym, "action": rv["action"],
                            "conviction": rv["conviction"], "reasoning": rv["reasoning"],
                            "analyst_note": rv.get("analyst_note") or "",
                            "researcher_note": rv.get("researcher_note") or "",
                            "trader_note": rv.get("trader_note") or "",
                            "risk_note": rv.get("risk_note") or "",
                        })
                        by_symbol[sym] = {"action": rv["action"],
                                          "conviction": rv["conviction"],
                                          "reasoning": rv["reasoning"],
                                          "agent_notes": {}}
                        continue
                    d = by_symbol.get(sym)
                    if not d:
                        continue
                    notes = d.get("agent_notes", {})
                    verdict_rows.append({
                        "cycle_id": cycle_id, "ts": now.isoformat(),
                        "symbol": sym, "action": d["action"],
                        "conviction": d["conviction"], "reasoning": d["reasoning"],
                        "analyst_note": notes.get("analyst", ""),
                        "researcher_note": notes.get("researcher", ""),
                        "trader_note": notes.get("trader", ""),
                        "risk_note": notes.get("risk", ""),
                    })
                # 必须在缓存循环完成后构建：by_symbol 此时才含全部（新鲜+缓存命中）裁定，
                # 否则 combine 收不到缓存命中的 hold，前 K 名会被兜底标 buy（回归 bug）
                agent_verdicts = {s: {"action": d["action"], "conviction": d["conviction"],
                                      "reasoning": d["reasoning"]}
                                  for s, d in by_symbol.items()}
                n_reused = len(by_symbol) - len(fresh_pool)
                if n_reused:
                    logger.info("智能体裁定缓存命中 %d/%d（跳过 LLM 调用）", n_reused, len(pool))
                if not fresh_pool and n_reused:
                    prog("LLM", 75, f"多智能体裁定缓存命中 {n_reused}/{len(pool)}")
                else:
                    prog("LLM", 75, f"智能体裁定完成（{len(by_symbol)} 只）")
                store.upsert_agent_verdicts(verdict_rows)
            except Exception as e:  # noqa: BLE001
                logger.warning("LLM 阶段失败，降级纯 ML: %s", e)

        # 9. 聚合 → 推荐（含目标数量，供模拟盘执行）
        from aiq.backtest.broker import round_buy_qty
        holdings_set = {p["symbol"] for p in store.query("SELECT symbol FROM paper_position")}
        recs = combine(predictions, news_scores, agent_verdicts,
                       w_ml=w_ml, w_news=w_news, w_agent=w_agent,
                       buy_threshold=buy_thr, sell_threshold=sell_thr,
                       holdings=holdings_set, board_map=board_map)
        rl_weights = _rl_advise(cfg, store, recs, snapshot)
        for r in recs:
            r["rl_weight"] = rl_weights.get(r["symbol"], 0.0)
        # 持仓风控（用户关注）：ML 相对分垫底的持仓股强制卖出建议（不依赖 LLM 裁定）
        recs = _holding_risk_sell(
            recs, holdings_set,
            float(cfg["signals"].get("sell_ml_threshold", 0.25)))
        prog("聚合", 85, "信号聚合 + RL 仓位建议")
        # RL 与信号融合（用户确认）：RL 建议减持 ≥5% 时否决买入，
        # 避免"算法买入 + RL 减持"自相矛盾（如欧林生物案例）
        for r in recs:
            if r["action"] == "buy" and r["rl_weight"] <= -0.05:
                r["action"] = "hold"
                r["confidence"] = min(r["confidence"], 0.2)
                r["reasons"].append("RL 建议减持，否决买入")
        store.executemany(
            "INSERT INTO signal(cycle_id, ts, symbol, ml_score, news_score, rl_weight, "
            "final_score, action, confidence, is_candidate) VALUES(?,?,?,?,?,?,?,?,?,?)",
            [(cycle_id, now.isoformat(), r["symbol"], r.get("ml_score"), r.get("news_score"),
              r.get("rl_weight"), r["final_score"], r["action"], r.get("confidence"),
              int(bool(r.get("is_candidate")))) for r in recs])
        active_recs = [r for r in recs if r["action"] in ("buy", "sell")]
        n_recs = len(active_recs)
        paper_capital = float(cfg["paper"]["initial_capital"])
        position_frac = float(sig.get("position_frac", 0.05))   # 单只基础建议仓位
        max_frac = float(sig.get("max_frac", 0.15))             # RL 增持后单只预算上限
        for r in active_recs:
            price = (snapshot.loc[snapshot["symbol"] == r["symbol"], "price"].iloc[0]
                     if (snapshot["symbol"] == r["symbol"]).any() else None)
            tq = None
            if r["action"] == "buy" and price:
                # RL 增持建议放大买入预算（delta>0 部分叠加到基础 5%）
                frac = min(max(position_frac + max(r.get("rl_weight", 0.0), 0.0), 0.01), max_frac)
                # target_qty = 目标持仓量：live 按 target−当前持仓 下单，防每周期重复买入（Codex P1）
                tq = round_buy_qty(r["symbol"], paper_capital * frac / price)
            elif r["action"] == "sell":
                tq = 0  # 目标清仓；实际卖出数量由 live 按当前可卖计算
            store.execute(
                "INSERT INTO recommendation(cycle_id, ts, symbol, action, ref_price, target_qty, "
                "confidence, reasons_json, pushed_flag) VALUES(?,?,?,?,?,?,?,?,0)",
                (cycle_id, now.isoformat(), r["symbol"], r["action"], price, tq,
                 r.get("confidence"), json.dumps(r.get("reasons", []), ensure_ascii=False)))

        # 10. 模拟盘（可跳过）
        if not dry_run:
            prog("模拟盘", 92, "模拟盘结算与成交")
            try:
                paper = PaperAccount(store, cfg)
                # T+1 结算：昨日买入今日可卖（否则卖出永远无法成交，audit HIGH bug）
                paper.settle(now.date().isoformat())
                for r in active_recs:
                    r["ts"] = now.isoformat()  # 修 paper_trade.ts 恒空（audit HIGH bug）
                # 实时撮合约束：由快照推导今日涨跌停价（昨收×(1±幅度)），
                # 一字涨停拒买/一字跌停拒卖，与回测约束一致（P0-5）
                from aiq.backtest.broker import BarInfo as _BarInfo
                from aiq.common.constants import price_limit_ratio as _plr
                st_syms = {r["symbol"] for r in store.query(
                    "SELECT symbol FROM instrument WHERE name LIKE '%ST%'")}
                bar_info: dict[str, _BarInfo] = {}
                for _, r in snapshot.iterrows():
                    sym = str(r["symbol"]).zfill(6)
                    price = float(r["price"]) if pd.notna(r.get("price")) else None
                    if not price:
                        continue
                    chg = float(r["change_pct"]) if pd.notna(r.get("change_pct")) else None
                    # 停牌判定：无涨跌幅，或涨跌幅为 0 且无成交量 → 视为不可交易
                    # （否则停牌股按昨收价被模拟盘成交，污染持仓/盈亏，codex 审查 P1-3）
                    suspended = chg is None or (
                        chg == 0.0 and pd.notna(r.get("volume")) and float(r["volume"]) <= 0)
                    ratio = 0.05 if sym in st_syms else _plr(sym)
                    prev = price / (1 + chg / 100.0) if chg is not None and chg > -100 else None
                    bar_info[sym] = _BarInfo(
                        open=price, suspended=suspended,
                        limit_up=round(prev * (1 + ratio), 2) if prev and not suspended else None,
                        limit_down=round(prev * (1 - ratio), 2) if prev and not suspended else None)
                executed = execute_recommendations(paper, active_recs, snapshot, cycle_id,
                                                   bar_info=bar_info)
                paper.mark_to_market({str(r["symbol"]).zfill(6): float(r["price"])
                                      for _, r in snapshot.iterrows()},
                                     now.isoformat())
                logger.info("模拟盘成交 %d 笔", len(executed))
            except Exception as e:  # noqa: BLE001
                logger.warning("模拟盘失败: %s", e)

        # 11. 推送（有新信号才推）
        if not dry_run:
            prog("推送", 95, "微信推送检查")
            _maybe_push(store, cfg, cycle_id, now, active_recs)

        status = "ok"
        prog("完成", 100, f"周期完成：{n_recs} 条买卖信号", status="done")
        logger.info("[%s] 完成: universe=%d recs=%d", cycle_id, n_universe, n_recs)
    except Exception as e:  # noqa: BLE001
        status = "error"
        prog("失败", 100, f"周期失败：{e}", status="error", error=str(e)[:300])
        logger.exception("周期 %s 失败: %s", cycle_id, e)
        store.log_cycle(cycle_id, now.isoformat(), (time.time() - t0) * 1000,
                        n_universe, n_recs, status, str(e))
        _release_cycle_lock(cfg)
        return {"status": status, "cycle_id": cycle_id, "error": str(e)}

    store.log_cycle(cycle_id, now.isoformat(), (time.time() - t0) * 1000,
                    n_universe, n_recs, status, None)
    _release_cycle_lock(cfg)
    return {"status": status, "cycle_id": cycle_id, "n_universe": n_universe, "n_recs": n_recs}


def _maybe_push(store: SqliteStore, cfg: dict, cycle_id: str, now: datetime,
                active_recs: list[dict]) -> None:
    """only_on_signal 模式：相对上一周期出现新买卖信号才推送。"""
    if cfg["push"]["mode"] != "only_on_signal":
        return
    if not active_recs:
        return
    since = now.strftime("%Y-%m-%d 00:00:00")
    if store.push_count_since(since) >= cfg["push"]["max_daily_pushes"]:
        logger.info("今日推送已达上限，跳过")
        return
    last = store.query(
        "SELECT symbol, action FROM recommendation WHERE cycle_id<>? AND ts>=? "
        "ORDER BY ts DESC LIMIT 50",
        (cycle_id, now.strftime("%Y-%m-%d 00:00:00")))
    last_set = {(r["symbol"], r["action"]) for r in last}
    new_signals = [r for r in active_recs if (r["symbol"], r["action"]) not in last_set]
    if len(new_signals) < cfg["push"]["min_new_signals_to_push"]:
        return

    title = f"AI量化信号 {now.strftime('%m-%d %H:%M')}"
    lines = [f"{'买' if r['action']=='buy' else '卖'} {r['symbol']} "
             f"分{r['final_score']:.2f} 置信{r.get('confidence', 0):.1f} "
             f"{'；'.join(r.get('reasons', []))[:80]}" for r in new_signals[:8]]
    text = "\n".join(lines)
    try:
        channel = WeixinChannel()
        import hashlib as _hashlib
        text_hash = _hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        result = channel.push(title, text)
        store.insert_push_log(now.isoformat(), "weixin", title, text_hash,
                              "ok" if result.ok else "failed")
        if result.ok:
            # 标记已推送（audit HIGH bug：此前 pushed_flag 恒 0，面板/去重看不到已推送记录）
            syms = [r["symbol"] for r in new_signals]
            ph = ",".join("?" * len(syms))
            store.execute(
                f"UPDATE recommendation SET pushed_flag=1, push_channel='weixin' "
                f"WHERE cycle_id=? AND symbol IN ({ph})",
                (cycle_id, *syms))
        logger.info("推送结果: %s", result)
    except Exception as e:  # noqa: BLE001
        store.insert_push_log(now.isoformat(), "weixin", title,
                              _hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], "error")
        logger.warning("推送失败: %s", e)
