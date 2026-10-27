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
import pandas as pd
from aiq.backtest.broker import round_buy_qty
from aiq.data.industry import load_industry_map
from aiq.data.sqlite_store import SqliteStore
from aiq.profiles import LEGACY, has_column
from aiq.signals.decision import build_decision_chain
from aiq.signals.regime import regime_params
from aiq.signals.sizing import effective_sizing
from aiq.signals.risk_rules import (apply_risk_rules, check_industry_drift,
                                    enforce_portfolio_caps,
                                    enforce_topk_industry_cap,
                                    holdings_rebalance_sell, rebalance_due)
from aiq.pipeline.stages._shared import CycleContext, Stage, ctx_profile

logger = logging.getLogger(__name__)


def profile_holdings(store: SqliteStore, profile: str) -> set[str]:
    """该轨当前持仓（板块双轨 2026-10-22）。

    轨是按代码前缀互斥划分的，所以即使迁移未跑（无 profile 列）也能正确
    过滤：legacy 轨不过滤，分轨按 `aiq.profiles` 的前缀归属判断。
    """
    rows = store.query("SELECT symbol FROM paper_position")
    syms = {str(r["symbol"]).zfill(6) for r in rows}
    if profile == LEGACY:
        return syms
    from aiq.config import load_config           # 延迟导入：避免 config 循环
    cfg = load_config()
    from aiq.profiles import profile_of_symbol
    return {s for s in syms if profile_of_symbol(s, cfg) == profile}


class AggregateStage(Stage):
    name = "聚合"
    fatal = True

    def run(self, ctx: CycleContext) -> None:
        # P（2026-08-09 同构重构）：决策链（regime/动量加成/combine/冷却/超跌/
        # 趋势/利空/LLM/空仓门/科创上限）单一来源 = aiq.signals.decision。
        # build_decision_chain——回放回测与实盘共享同一决策链（方法论修复）。
        # P（2026-10-22 板块双轨）：持仓按轨过滤——子上下文的 universe/predictions
        # 已只含本轨股票，持仓也必须同口径，否则另一轨的持仓会把候选全降级成
        # "已持仓不加仓"（旧 `max_star_frac` 时代的隐性互相干扰）。
        holdings_set = profile_holdings(ctx.store, ctx_profile(ctx))
        ctx.holdings = holdings_set
        ctx.recs, ctx.regime = build_decision_chain(
            ctx.cfg, ctx.predictions, ctx.features, ctx.news_scores,
            ctx.agent_verdicts, holdings_set,
            index_bars=(ctx.view.market_index("000300")
                        if ctx.view is not None else None),
            snapshot=ctx.snapshot, store=ctx.store, now=ctx.now,
            cycle_id=ctx.cycle_id,
              persist_regime=not ctx.dry_run,
            bars_provider=(lambda syms: ctx.view.bars_bulk_map(list(syms))
                           if ctx.view is not None else None))
        rp = regime_params(ctx.cfg, ctx.regime)
        recs = ctx.recs
        # P0-4 持仓生命周期规则（时间止损/成本止损/移动止盈/MA/事件）——
        # 实盘侧保留（回测侧由 backtest.engine 风控钩子替代，见 plan 0.3）
        rules_cfg = dict(ctx.cfg.get("risk_rules", {}))
        # P：regime 参数覆盖（牛市放宽移动止盈让利润奔跑 / 熊市收紧 + 限持仓数）
        rules_cfg["trailing_stop_pct"] = rp["trailing_stop_pct"]
        rules_cfg["max_positions"] = rp["max_positions"]
        try:
            ind_map = load_industry_map(ctx.store)
        except Exception:  # noqa: BLE001
            ind_map = None
        # 2026-10-26 复核（第 3 轮）：_nav 必须在**风控开关之外**初始化。
        # 上一轮把 `_nav = None` 写在了 `if rules_cfg.enabled` 块内，而下方
        # 计算买单股数时（块外）无条件读 _nav → **关闭风控时 NameError**。
        # 当前生产风控开启所以没触发，但这是真实崩溃路径。
        _nav: float | None = None
        if rules_cfg.get("enabled", True):
            meta = _holdings_meta(ctx.store, ctx.snapshot, ctx_profile(ctx))
            bars_lookup = {}
            if ctx.view is not None:
                try:
                    bars_lookup = ctx.view.bars_bulk_map(sorted(holdings_set))
                except Exception:  # noqa: BLE001
                    bars_lookup = {}
            recs = apply_risk_rules(recs, meta, bars_lookup, ctx.news_scores,
                                    rules_cfg, ctx.now.date().isoformat())
            # P（2026-08-11 持仓替换）：实盘补齐回测引擎的 TopkDropout 语义——
            # 持仓不在 top5 且分低于新买最低分 → 卖（不卖高买低；接线前满仓后
            # 组合锁死，是回测 +30% vs 实盘 0 换手的分叉根源）。
            # 顺序：风控卖出 → 替换卖出 → 组合上限。
            _sig = ctx.cfg.get("signals", {})
            if bool(_sig.get("holdings_rebalance", True)):
                # P（2026-09-10 换仓频率收敛）：实盘 30 分钟周期 vs 回测
                # label_h=20 交易日调仓——原"每日一次"守卫仍允许每天换一批
                # （实证 21 个交易日 20 天都在换、单日最多换 8 只），与模型
                # 20 日预测周期结构性错配。回测两窗口实证：每日换仓 -19.7%，
                # 20 交易日 +11.3%（唯一两窗口均为正）。现按 signals.
                # rebalance_every_days（缺省 0=用 ml.label_h）做交易日间隔门，
                # 并以 signals.max_drop（缺省 0=不限）限单次替换只数——与回测
                # 引擎 backtest.max_drop/rebalance_every 同源语义。
                _every = int(_sig.get("rebalance_every_days", 0) or 0)
                if _every <= 0:
                    _every = int(ctx.cfg.get("ml", {}).get("label_h", 1) or 1)
                if rebalance_due(ctx.store, ctx.now, _every,
                                 profile=getattr(ctx, "profile", None)):
                    # 2026-10-27（审计 P1）：当日已买入的持仓当周期不再生成
                    # "替换卖出"（T+1 无法成交，只会制造无效推荐/推送）。
                    _bought_today: set[str] = set()
                    try:
                        _d0 = pd.Timestamp(ctx.now).strftime("%Y-%m-%d")
                        _sql_bt = ("SELECT DISTINCT symbol FROM paper_trade "
                                   "WHERE substr(ts, 1, 10)=? AND side='buy'")
                        _args_bt: list = [_d0]
                        _prof_bt = getattr(ctx, "profile", None)
                        if _prof_bt is not None:
                            _sql_bt += " AND profile=?"
                            _args_bt.append(_prof_bt)
                        _bought_today = {str(r["symbol"]).zfill(6)
                                         for r in ctx.store.query(_sql_bt, tuple(_args_bt))}
                    except Exception as _e_bt:  # noqa: BLE001
                        logger.warning("当日买入查询失败（跳过 T+1 守卫）: %s", _e_bt)
                    recs = holdings_rebalance_sell(
                        recs, ctx.predictions, holdings_set,
                        top_k=int(_sig.get("top_k_recommend", 5)),
                        max_drop=int(_sig.get("max_drop", 0) or 0),
                        bought_today=_bought_today)
            # 2026-10-26 审计 P1-5：把**真实每笔仓位**（effective_sizing 的
            # position_frac）传给组合约束，替代旧的 max_ind/3 启发式。
            _pf_real = None
            try:
                from aiq.signals.sizing import effective_sizing as _es
                _br0 = None
                if ctx.snapshot is not None and not ctx.snapshot.empty:
                    _c0 = pd.to_numeric(ctx.snapshot.get("change_pct"),
                                        errors="coerce").dropna()
                    if len(_c0) > 10:
                        _br0 = float((_c0 > 0).mean())
                _pf_real = float(_es(ctx.cfg, ctx.regime, _br0)["position_frac"])
            except Exception as _e:  # noqa: BLE001
                logger.warning("读取真实仓位失败（回退启发式）: %s", _e)
            # 2026-10-26 复核（第一性原理评估第 7 条）：分母必须是**真实 NAV**
            # （现金 + 持仓市值），不是初始资金。账户亏损后，同样的名义买入金额
            # 占当前净值的比例更高；用初始资金当分母会**低估**行业集中度。
            # 取不到账户状态时回退初始资金（旧行为），不阻断决策。
            _nav = None
            try:
                _acc = ctx.store.query_one(
                    "SELECT cash FROM paper_account WHERE profile=?",
                    (getattr(ctx, "profile", "legacy"),))
                _cash = float((_acc or {}).get("cash") or 0.0)
                _mv = 0.0
                for _p in ctx.store.query(
                        "SELECT qty, last_price, avg_cost FROM paper_position "
                        "WHERE profile=? AND qty>0",
                        (getattr(ctx, "profile", "legacy"),)):
                    _q = float(_p["qty"] or 0)
                    _px = float(_p["last_price"] or _p["avg_cost"] or 0)
                    _mv += _q * _px
                if _cash + _mv > 0:
                    _nav = _cash + _mv
            except Exception as _e:  # noqa: BLE001
                logger.warning("读取真实 NAV 失败（回退初始资金）: %s", _e)
            if _nav is None:
                _nav = float((ctx.cfg.get("paper") or {}).get(
                    "initial_capital", 0) or 0)
            recs = enforce_portfolio_caps(recs, meta, ind_map, rules_cfg,
                                          position_frac=_pf_real,
                                          account_capital=_nav)
            logger.info("组合约束分母：NAV=%.0f（%s）",
                        _nav, "真实账户" if _nav else "缺省")
        # P（2026-08-24 行业分散）：TOP-K 行业硬配额——模型行业编码 17% gain
        # 致 TOP5 全挤同一行业（当日实证通信设备 33/33 全 89%+），组合波动被
        # 单一行业贝塔主导。每行业最多 max_per_industry_topk（默认 2）只。
        _sig_k = ctx.cfg.get("signals", {})
        recs = enforce_topk_industry_cap(
            recs, ind_map,
            max_per=int(_sig_k.get("max_per_industry_topk", 2)),
            top_k=int(_sig_k.get("top_k_recommend", 5)))
        # P（2026-08-24 行业偏离监控）：主导行业近 20 日实际跑输市场 5pt+ →
        # 告警落库（主线切换早期烟雾报警；异常静默不阻断周期）
        if ind_map and not ctx.dry_run:
            check_industry_drift(ctx.store, recs, ind_map, ctx.now, cfg=ctx.cfg,
                                 top_k=int(_sig_k.get("top_k_recommend", 5)))
        # P（2026-08-04 第一性原理重写）：删除 RL veto 层——审计 R8：RL 训练在
        sig = ctx.cfg.get("signals", {})
        ctx.recs = recs
        ctx.prog("聚合", 85, f"信号聚合 + 风险规则 + RL 仓位建议（regime={ctx.regime}）")
        # 落库 signal / recommendation（dry_run 诊断路径跳过，见下）
        cycle_id = ctx.cycle_id
        now_iso = ctx.now.isoformat()
        # 板块双轨：signal/recommendation 增加 profile 列（迁移后存在；旧库
        # 无该列时自动退回原 SQL，保证单测与回滚可用）
        _sig_pf = has_column(ctx.store, "signal")
        _rec_pf = has_column(ctx.store, "recommendation")
        if not ctx.dry_run:
            if _sig_pf:
                ctx.store.executemany(
                    "INSERT INTO signal(cycle_id, ts, symbol, ml_score, news_score, "
                    "final_score, action, confidence, is_candidate, raw_score, reasons, profile) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    [(cycle_id, now_iso, r["symbol"],
                      r.get("raw_score", r.get("ml_score")), r.get("news_score"),
                      r["final_score"], r["action"], r.get("confidence"),
                      int(bool(r.get("is_candidate"))), r.get("raw_score"),
                      "；".join(str(x) for x in (r.get("reasons") or []))[:500] or None,
                      ctx_profile(ctx))
                     for r in recs])
            else:
                ctx.store.executemany(
                    "INSERT INTO signal(cycle_id, ts, symbol, ml_score, news_score, "
                    "final_score, action, confidence, is_candidate, raw_score, reasons) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    [(cycle_id, now_iso, r["symbol"],
                      # P（2026-08-11 用户指出）：ml_score 落库存真实模型分——
                      # 原存 combine 池内归一化分（池外全 0.5——面板显示无区分度，
                      # 用户误判"高分没进 LLM"）；真实分在 raw_score（全市场有值）
                      r.get("raw_score", r.get("ml_score")), r.get("news_score"),
                      r["final_score"], r["action"], r.get("confidence"),
                      int(bool(r.get("is_candidate"))), r.get("raw_score"),
                      "；".join(str(x) for x in (r.get("reasons") or []))[:500] or None)
                     for r in recs])
        active_recs = [r for r in recs if r["action"] in ("buy", "sell")]
        ctx.active_recs = active_recs
        ctx.n_recs = len(active_recs)
        # 2026-10-26 复核（第 2 轮）：**买单金额的资金基准也必须是真实 NAV**。
        # 上一轮只把组合约束的分母改成 NAV，而这里计算目标股数仍按
        # initial_capital —— 审计指出"实际买单仍按初始资金计算，仍可能超限"。
        # 现在两者同源：NAV 可用则用它（_nav 在本函数前段已算好），否则回退。
        paper_capital = (float(_nav) if _nav
                         else float(ctx.cfg["paper"]["initial_capital"]))
        # P（2026-08-16 parity）：仓位语义单一实现 = signals.sizing.effective_sizing
        # （实盘/回放/回测引擎三处共用；熊市宽度减半在内——breadth 从快照重算，
        # 仅用于仓位减半，非决策）
        breadth = None
        if ctx.snapshot is not None and not ctx.snapshot.empty:
            _chg = pd.to_numeric(ctx.snapshot.get("change_pct"), errors="coerce").dropna()
            if len(_chg) > 10:
                breadth = float((_chg > 0).mean())
        _sizing = effective_sizing(ctx.cfg, ctx.regime, breadth)
        position_frac = _sizing["position_frac"]
        max_frac = _sizing["max_frac"]
        # C10（2026-10-27 审计）：**等风险仓位接线**。此前 portfolio.rules.
        # sigma_position_fracs / risk_rules.sigma_sizing_fracs 全仓库零调用点，
        # position_risk_target 虽在 config_schema 里声明（默认 0）却永远不会生效
        # ——"配置存在≠生效"。现接到 target_qty 计算处：target>0 时单只目标仓位
        # = target/σ_ann（裁剪到 ±floor/cap 倍 base），σ 由 as-of bars 现算；
        # σ 不可用/缺数据 → 该只回退 base_frac（风控不静默失效）。
        # 默认 0 → sigma_sizing_fracs 返回全 base_frac，与旧行为逐字一致。
        _sigma_fracs: dict[str, float] | None = None
        _rr_all = dict(ctx.cfg.get("risk_rules", {}) or {})
        if float(_rr_all.get("position_risk_target", 0.0) or 0.0) > 0:
            _buy_syms = [r["symbol"] for r in active_recs if r["action"] == "buy"]
            if _buy_syms:
                try:
                    _bars_buy: dict = {}
                    if ctx.view is not None:
                        _bars_buy = ctx.view.bars_bulk_map(sorted(_buy_syms))
                    from aiq.signals.risk_rules import sigma_sizing_fracs
                    _sigma_fracs = sigma_sizing_fracs(
                        _bars_buy, _buy_syms, position_frac, _rr_all)
                    logger.info("等风险仓位接线：%d 只，base=%.3f，实际 %.3f~%.3f",
                                len(_sigma_fracs), position_frac,
                                min(_sigma_fracs.values()),
                                max(_sigma_fracs.values()))
                except Exception as _e_sig:  # noqa: BLE001
                    logger.warning("等风险仓位计算失败（回退固定仓位）: %s", _e_sig)
                    _sigma_fracs = None
        snap = ctx.snapshot
        for r in active_recs:
            price = None
            tq = None
            if snap is not None:
                m = snap["symbol"] == r["symbol"]
                if m.any():
                    price = float(snap.loc[m, "price"].iloc[0])
            if r["action"] == "buy" and price:
                # P（2026-08-12）：RL 已删除——目标数量按 regime 基础仓位
                # C10：等风险模式（position_risk_target>0）按该只 σ 调整后的
                # position_frac；否则 _pf_i == position_frac（旧行为不变）。
                _pf_i = position_frac
                if _sigma_fracs:
                    _pf_i = float(_sigma_fracs.get(
                        str(r["symbol"]).zfill(6), position_frac))
                frac = min(max(_pf_i, 0.01), max_frac)
                tq = round_buy_qty(r["symbol"], paper_capital * frac / price)
            elif r["action"] == "sell":
                tq = 0
            # P（2026-08-04 三路审计 H2）：tq 写回内存 rec——原来只插库不回传，
            # 执行器 rec.get("target_qty") 恒 None → 回退 5% 默认预算。
            r["target_qty"] = tq
            # P（2026-08-07 HuntPipeline #5）：dry_run（replay_today_decision 诊断
            # 路径）不写 recommendation——原实现回放 sell 行写入后触发实盘 24h
            # 卖出冷却（'SELECT symbol FROM recommendation WHERE action='sell''），
            # 诊断干扰实盘决策。signal 表同理跳过。
            if ctx.dry_run:
                continue
            if _rec_pf:
                ctx.store.execute(
                    "INSERT INTO recommendation(cycle_id, ts, symbol, action, ref_price, "
                    "target_qty, confidence, reasons_json, pushed_flag, profile) "
                    "VALUES(?,?,?,?,?,?,?,?,0,?)",
                    (cycle_id, now_iso, r["symbol"], r["action"], price, tq,
                     r.get("confidence"),
                     json.dumps(r.get("reasons", []), ensure_ascii=False), ctx_profile(ctx)))
            else:
                ctx.store.execute(
                    "INSERT INTO recommendation(cycle_id, ts, symbol, action, ref_price, target_qty, "
                    "confidence, reasons_json, pushed_flag) VALUES(?,?,?,?,?,?,?,?,0)",
                    (cycle_id, now_iso, r["symbol"], r["action"], price, tq,
                     r.get("confidence"), json.dumps(r.get("reasons", []), ensure_ascii=False)))


def _holdings_meta(store: SqliteStore, snapshot: pd.DataFrame | None,
                   profile: str = LEGACY) -> dict[str, dict]:
    """持仓元信息（buy_date/avg_cost/last_price/peak_price）供风险规则使用。

    板块双轨：只返回本轨持仓（风控的行业占比/持仓数上限都按轨单独计算）。
    """
    meta: dict[str, dict] = {}
    rows = store.query("SELECT symbol, qty, avg_cost, buy_date, peak_price, last_price "
                       "FROM paper_position")
    _mine = profile_holdings(store, profile) if profile != LEGACY else None
    px: dict[str, float] = {}
    if snapshot is not None and not snapshot.empty:
        for _, r in snapshot.iterrows():
            try:
                px[str(r["symbol"]).zfill(6)] = float(r["price"])
            except (TypeError, ValueError):
                continue
    for p in rows:
        sym = str(p["symbol"]).zfill(6)
        if _mine is not None and sym not in _mine:
            continue
        last = px.get(sym) or p.get("last_price") or p.get("avg_cost")
        meta[sym] = {"buy_date": p.get("buy_date"), "avg_cost": p.get("avg_cost"),
                     "last_price": last, "peak_price": p.get("peak_price") or last,
                     "qty": int(p.get("qty") or 0)}  # P：行业占比按市值计算需要股数
    return meta


# ---------------------------------------------------------------------------
# 9. 模拟盘
# ---------------------------------------------------------------------------
