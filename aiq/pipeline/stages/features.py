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
from aiq.data.industry import load_industry_map
from aiq.data.point_in_time import PointInTimeView
from aiq.features.pipeline import load_sentiment_by_date, compute_features
from aiq.ml import registry
from aiq.pipeline.stages._shared import CycleContext, CycleFatal, Stage

logger = logging.getLogger(__name__)


def _build_ind_mom(ctx: CycleContext, asof) -> dict | None:
    """全市场口径行业动量（M4，2026-08-21）——与训练同 population。

    训练侧 build_industry_momentum(bars_by_symbol=全市场)；实盘若用
    ctx.universe（候选子集）构建会造成行业均值 population 漂移 → 分布
    不一致。此处直接查 store 全市场近 130 自然日收盘（≈88 交易日，
    覆盖 60 日窗口 + shift 余量），as-of 安全（≤ 今日库内数据）。
    任何异常返回 None → 列全 NaN，不崩周期。
    """
    try:
        from aiq.features.pipeline import build_industry_momentum
        _lo = (pd.Timestamp(asof) - pd.Timedelta(days=130)).strftime("%Y-%m-%d")
        _rows = ctx.store.query(
            "SELECT symbol, trade_date, close FROM daily_bar "
            "WHERE trade_date >= ? AND symbol != '000300'", (_lo,))
        if not _rows:
            return None
        _bdf = pd.DataFrame(_rows)
        _bars = {s: g[["trade_date", "close"]]
                 for s, g in _bdf.groupby("symbol")}
        return build_industry_momentum(_bars, load_industry_map(ctx.store))
    except Exception as e:  # noqa: BLE001
        logger.warning("行业动量构建失败（列将全 NaN，因子本周期失效）: %s", e)
        return None


def _build_ind_state(ctx: CycleContext, asof) -> dict | None:
    """全市场口径行业状态（P 2026-08-24）——与训练同 population。

    资金流（fund_flow_daily 深历史 2021-07 起）+ PB 估值 → 行业聚合状态
    （flow 强度/NEWHIGH 占比/RSI 中位/PB 分位）。查询窗口与 _build_ind_mom
    同（近 130 自然日，覆盖 60 日窗口 + PB 250 分位用库内全历史——分位
    窗口越长越稳，训练侧为全历史，实盘近似可接受）。异常返回 None。
    """
    try:
        from aiq.features.pipeline import build_industry_state
        _lo = (pd.Timestamp(asof) - pd.Timedelta(days=130)).strftime("%Y-%m-%d")
        _rows = ctx.store.query(
            "SELECT symbol, trade_date, close FROM daily_bar "
            "WHERE trade_date >= ? AND symbol != '000300'", (_lo,))
        if not _rows:
            return None
        _bdf = pd.DataFrame(_rows)
        _bars = {s: g[["trade_date", "close"]]
                 for s, g in _bdf.groupby("symbol")}
        _ff = pd.DataFrame(ctx.store.query(
            "SELECT trade_date, symbol, main_net, amount FROM fund_flow_daily "
            "WHERE trade_date >= ?", (_lo,)))
        try:
            _pv = pd.DataFrame(ctx.store.query(
                "SELECT trade_date, symbol, pb_mrq FROM daily_valuation "
                "WHERE pb_mrq IS NOT NULL"))
        except Exception:  # noqa: BLE001
            _pv = None
        try:
            _cu = pd.DataFrame(ctx.store.query(
                "SELECT trade_date, symbol, close FROM commodity_daily"))
        except Exception:  # noqa: BLE001
            _cu = None
        # P（2026-08-25 紧急修复）：`_ff or None` 对 DataFrame 求布尔抛
        # "truth value is ambiguous" → _build_ind_state 无条件失败 → 行业状态
        # 特征全 NaN → filler 填充 → 打分退化（生产 dry-run 07:15 实证 recs=1）。
        # 显式空值判断替代 or 短路。
        _ff_safe = None if _ff is None or _ff.empty else _ff
        return build_industry_state(_bars, load_industry_map(ctx.store),
                                    _ff_safe, _pv, _cu)
    except Exception as e:  # noqa: BLE001
        logger.warning("行业状态构建失败（列将全 NaN，因子本周期失效）: %s", e)
        return None


class FeatureStage(Stage):
    name = "特征"
    fatal = True

    def run(self, ctx: CycleContext) -> None:
        # P：asof 用数据末日截断——跨日 force 周期（如 00:30 凌晨）
        # asof=新一天但数据末日是昨天 → 当日切片为空 → "特征计算为空"崩溃。
        # 数据末日之前取 ctx.now，之后回退到末日 15:00（收盘后语义）。
        # P（2026-08-25 根因修复）：数据末日判定必须看行数——当日/故障日只有
        # 零星行（fetch 故障实证：8-25 仅 1 行 → 切片 1 行 → recs=1；手动周期
        # 增量无新行 → 切片空 → "特征计算为空"）。行数 <1000 回退上一交易日
        # （盘中用昨日收盘打分 = 防未来函数的正确语义）。
        _mx = ctx.store.query_one("SELECT MAX(trade_date) AS mx FROM daily_bar")
        _max_date = _mx["mx"] if _mx and _mx["mx"] else ctx.now.date().isoformat()
        if _max_date:
            _cnt = ctx.store.query_one(
                "SELECT COUNT(*) AS n FROM daily_bar WHERE trade_date=?",
                (_max_date,))["n"]
            if int(_cnt or 0) < 1000:
                _prev = ctx.store.query_one(
                    "SELECT MAX(trade_date) AS m FROM daily_bar WHERE trade_date<?",
                    (_max_date,))
                if _prev and _prev["m"]:
                    logger.warning("数据末日 %s 仅 %s 行（故障/盘中），asof 回退上一"
                                   "交易日 %s", _max_date, _cnt, _prev["m"])
                    _max_date = _prev["m"]
        _asof = ctx.now
        if _asof.date().isoformat() > str(_max_date)[:10]:
            _asof = pd.Timestamp(f"{str(_max_date)[:10]} 15:00")
            logger.info("asof 回退到数据末日 %s（当前 %s 无当日数据）", _asof, ctx.now)
        view = PointInTimeView(ctx.store, _asof, registry.current_data_version(),
                               intraday_snapshot=ctx.snapshot)
        ctx.view = view
        ctx.asof = _asof
        feature_version = registry.gen_feature_version()
        sentiment = load_sentiment_by_date(ctx.store)
        # P：市场状态特征（牛熊 regime；实盘宽度/离散度来自当日快照，as-of）
        from aiq.features.pipeline import build_market_state
        market_state = build_market_state(
            view.market_index("000300"), sentiment_by_date=sentiment,
            snapshot=ctx.snapshot, asof_date=ctx.now.date().isoformat())
        # P（2026-08-13 估值透传）：实盘加载逐日估值（pe/pb/换手/市值）供特征
        # ——否则估值特征列全 NaN，估值因子实盘失效（训练有、推理无 = 分布错位）
        valuation_by_symbol: dict[str, pd.DataFrame] = {}
        try:
            _val = ctx.store.load_valuation_many(
                list(ctx.universe), registry.current_data_version())
            for _sym, _rows in _val.items():
                if _rows:
                    valuation_by_symbol[_sym] = pd.DataFrame(_rows)
        except Exception as _e:  # noqa: BLE001
            logger.warning("估值数据加载失败（估值特征全 NaN）: %s", _e)
        features = compute_features(getattr(ctx, "asof", ctx.now), view, ctx.universe,
                                    feature_version,
                                    sentiment_by_date=sentiment,
                                    industry_map=load_industry_map(ctx.store),
                                    market_state_by_date=market_state,
                                    valuation_by_symbol=valuation_by_symbol,
                                    industry_momentum_by_date=_build_ind_mom(ctx, _asof),
                                    industry_state_by_date=_build_ind_state(ctx, _asof))
        if features is None or features.empty:
            raise CycleFatal("特征计算为空")
        ctx.features = features
        ctx.prog("特征", 15, f"特征计算完成（{len(features)} 行）")


# ---------------------------------------------------------------------------
# 5. ML 推理
# ---------------------------------------------------------------------------
