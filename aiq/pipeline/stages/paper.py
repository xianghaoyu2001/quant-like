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
import pandas as pd
from aiq.backtest.broker import BarInfo
from aiq.common.constants import price_limit_ratio
from aiq.paper.account import PaperAccount
from aiq.paper.live import execute_recommendations
from aiq.pipeline.stages._shared import CycleContext, Stage, ctx_profile

logger = logging.getLogger(__name__)


def _breaker_fired_today(store, today: str, profile: str = "legacy") -> bool:
    """组合熔断当日是否已触发（app_state 记录）——单日一次语义。

    减半是日级去风险动作，不是 30 分钟级；回撤未恢复时每周期再减半会把
    仓位磨到零，故当日首次触发后其余周期不再触发。

    板块双轨：两轨各自持有各自的熔断标记（否则一轨熔断会把另一轨也锁死一天）。
    """
    key = "circuit_breaker_date" if profile == "legacy" else f"circuit_breaker_date:{profile}"
    row = store.query_one("SELECT v FROM app_state WHERE k=?", (key,))
    return bool(row and row["v"] == today)


# ---------------------------------------------------------------------------
# 8. 聚合 → 推荐
# ---------------------------------------------------------------------------
class PaperStage(Stage):
    name = "模拟盘"

    def run(self, ctx: CycleContext) -> None:
        if ctx.dry_run:
            return
        # P（2026-08-04 第一性原理重写，审计 EndToEnd P0-1）：非交易时段门——
        # 旧实现夜间/周末 force 周期用 stale 快照价真实成交（00:18/21:02/22:03
        # 实证：5 笔夜间成交）；交易时段 = 09:15-15:05。时段外周期只产出建议
        # 不成交（回测/模拟盘统一 T+1 开盘语义的方向）。
        from aiq.common.timezone import now as _tz
        _hm = ctx.now.strftime("%H:%M") if ctx.now.tzinfo else _tz().strftime("%H:%M")
        _in_session = "09:15" <= _hm <= "15:05"
        if not _in_session:
            ctx.prog("模拟盘", 92, "非交易时段（09:15-15:05 外），只产建议不成交")
            logger.info("非交易时段 %s，模拟盘跳过成交（仅记录推荐）", _hm)
            return
        ctx.prog("模拟盘", 92, "模拟盘结算与成交")
        try:
            # P（2026-10-22 板块双轨）：每个轨一套独立虚拟账户（现金/持仓/权益
            # /结算日/熔断标记全部隔离）。profile 由子上下文带入，legacy 单轨
            # 模式与原行为一致。
            paper = PaperAccount(ctx.store, ctx.cfg, profile=ctx_profile(ctx))
            # 组合熔断（D 配置）：峰值回撤超阈值 → 当日首次触发时组合减半仓
            # 单日一次（app_state 记录）——减半是日级去风险动作，不是 30 分钟级；
            # 防止回撤未恢复时每周期再减半把仓位磨到零。
            _snap_total = None
            try:
                _px_map: dict[str, float] = {}
                if ctx.snapshot is not None:
                    for _, _r in ctx.snapshot.iterrows():
                        try:
                            _px_map[str(_r["symbol"]).zfill(6)] = float(_r["price"])
                        except (TypeError, ValueError):
                            continue
                _snap_total = paper.broker.cash + paper.broker.market_value(_px_map)
            except Exception as _e:  # noqa: BLE001
                logger.warning("熔断净值计算失败（跳过熔断）: %s", _e)
            if _snap_total:
                from aiq.signals.risk_rules import circuit_breaker_drawdown
                _today = ctx.now.date().isoformat()
                if (not _breaker_fired_today(ctx.store, _today, ctx_profile(ctx))
                        and circuit_breaker_drawdown(ctx.store, ctx.cfg, _today, _snap_total)):
                    _key = ("circuit_breaker_date" if ctx_profile(ctx) == "legacy"
                            else f"circuit_breaker_date:{ctx_profile(ctx)}")
                    ctx.store.execute(
                        "INSERT OR REPLACE INTO app_state(k,v) VALUES(?, ?)",
                        (_key, _today))
                    half_sells = []
                    for _sym, _pos in paper.broker.positions.items():
                        if _pos.qty <= 0:
                            continue
                        half_sells.append({
                            "symbol": _sym,
                            "action": "sell",
                            "target_qty": max(int(_pos.qty // 2), 1),
                            "ref_price": None,
                            "confidence": 1.0,
                            "final_score": 0.0,
                            "reasons": ["熔断：组合回撤超阈值，减半仓"],
                        })
                    ctx.active_recs = [r for r in ctx.active_recs
                                       if r["action"] != "sell"] + half_sells
                    ctx.prog("模拟盘", 90, "熔断减半")
            paper.settle(ctx.now.date().isoformat())
            for r in ctx.active_recs:
                r["ts"] = ctx.now.isoformat()
            # 实时撮合约束：由快照推导今日涨跌停价（昨收×(1±幅度)）
            st_syms = {r["symbol"] for r in ctx.store.query(
                "SELECT symbol FROM instrument WHERE name LIKE '%ST%'")}
            bar_info: dict[str, BarInfo] = {}
            snap = ctx.snapshot
            if snap is not None:
                for _, r in snap.iterrows():
                    sym = str(r["symbol"]).zfill(6)
                    try:
                        price = float(r["price"])
                    except (TypeError, ValueError):
                        continue
                    if not price:
                        continue
                    try:
                        chg = float(r["change_pct"])
                    except (TypeError, ValueError):
                        chg = None
                    suspended = chg is None or (
                        chg == 0.0 and pd.notna(r.get("volume"))
                        and float(r["volume"] or 0) <= 0)
                    ratio = price_limit_ratio(sym, is_st=sym in st_syms)
                    prev = price / (1 + chg / 100.0) if chg is not None and chg > -100 else None
                    bar_info[sym] = BarInfo(
                        open=price, suspended=suspended,
                        limit_up=round(prev * (1 + ratio), 2) if prev and not suspended else None,
                        limit_down=round(prev * (1 - ratio), 2) if prev and not suspended else None)
            # 2026-10-26 审计 P1-7：**报价新鲜度闸门**。
            # 标签口径是 T+1 开盘入场，而生产用周期前段的快照撮合——实测周期耗时
            # 656~692 秒，模型推理在 09:46 左右，成交价却来自 09:35 的快照（约 11 分钟前）。
            # 旧实现无任何年龄检查，模拟盘等于"用过期报价成交"。
            # 这里：快照年龄超过 paper.max_quote_age_minutes（默认 20 分钟）→
            # **跳过新买入**（卖出与持仓风控照常执行，不阻断止损），并在信号里写明原因。
            _max_age = float((ctx.cfg.get("paper") or {}).get("max_quote_age_minutes", 20) or 20)
            _q_age: float | None = None
            # 优先用 ctx.snapshot_ts（采集时刻，2026-10-26 起 SnapshotStage 记录）；
            # 兜底才看快照帧的 ts 列（旧路径/回放可能带）。两者都没有 → 不判断。
            _qts_raw = getattr(ctx, "snapshot_ts", None)
            if _qts_raw is None and snap is not None and "ts" in snap.columns:
                try:
                    _qts_raw = snap["ts"].iloc[0]
                except Exception:  # noqa: BLE001
                    _qts_raw = None
            if _qts_raw is not None:
                try:
                    _qts = pd.to_datetime(_qts_raw)
                    if pd.notna(_qts):
                        if getattr(_qts, "tzinfo", None) is None:
                            _qts = _qts.tz_localize(ctx.now.tzinfo)
                        # 2026-10-26 复核 P1-7：年龄必须用**真实的当前时刻**算。
                        # ctx.now 是周期开始时间（快照也在那一刻采集），用它
                        # 在数学上恒等于 0 → 闸门永远不会触发。用 _tz()（真实 now）。
                        _q_age = (_tz() - _qts).total_seconds() / 60.0
                except Exception:  # noqa: BLE001
                    _q_age = None
            if _q_age is not None and _q_age > _max_age:
                _n_buy = sum(1 for r in ctx.active_recs if r.get("action") == "buy")
                logger.warning("模拟盘报价陈旧 %.1f 分钟 > %.1f 分钟：本周期跳过 %d 笔新买入"
                               "（卖出/风控不受影响）", _q_age, _max_age, _n_buy)
                _kept, _degraded = [], []
                for r in ctx.active_recs:
                    if r.get("action") != "buy":
                        _kept.append(r)
                        continue
                    r2 = dict(r)
                    r2["action"] = "hold"
                    r2["reasons"] = list(r.get("reasons") or []) + [
                        "报价陈旧 %.0f 分钟（>%.0f）→ 跳过买入" % (_q_age, _max_age)]
                    _degraded.append(r2)
                ctx.active_recs = _kept + _degraded
            elif _q_age is not None:
                logger.info("模拟盘报价年龄 %.1f 分钟（阈值 %.0f）→ 允许成交", _q_age, _max_age)
            executed = execute_recommendations(paper, ctx.active_recs, snap, ctx.cycle_id,
                                               bar_info=bar_info)
            px = {}
            if snap is not None:
                for _, r in snap.iterrows():
                    try:
                        px[str(r["symbol"]).zfill(6)] = float(r["price"])
                    except (TypeError, ValueError):
                        continue
            paper.mark_to_market(px, ctx.now.isoformat())
            logger.info("模拟盘成交 %d 笔", len(executed))
        except Exception as e:  # noqa: BLE001
            logger.warning("模拟盘失败: %s", e)


# ---------------------------------------------------------------------------
# 10. 盘中异动告警（持仓跌幅）
# ---------------------------------------------------------------------------
