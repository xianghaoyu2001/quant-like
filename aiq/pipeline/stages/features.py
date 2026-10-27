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
import gc
import logging
import threading
import time
from pathlib import Path
from typing import Sequence

import pandas as pd
from aiq.data.industry import load_industry_map
from aiq.data.point_in_time import PointInTimeView
from aiq.features.pipeline import (CRITICAL_COVERAGE_COLS,
                                   FEATURE_CONTRACT_VERSION,
                                   _add_snapshot_features,
                                   _neutralize_snapshot_features,
                                   compute_features,
                                   live_feature_cache_components,
                                   live_feature_cache_key,
                                   live_feature_cache_path,
                                   live_feature_fingerprint,
                                   live_feature_universe_fp,
                                   load_live_feature_cache_payload,
                                   load_sentiment_by_date,
                                   prune_live_feature_cache,
                                   save_live_feature_cache)
from aiq.ml import registry
from aiq.pipeline.stages._shared import CycleContext, CycleFatal, Stage

logger = logging.getLogger(__name__)


class _CacheDisabled(Exception):
    """配置 ml.live_feature_cache=false 时用：跳过缓存读写，直接走全量重算。

    2026-10-28：生产机 16GB，缓存按稳定宇宙冷跑 +41% 内存会 OOM，
    默认关闭；用异常而非 if/else 是为了让"关闭"复用同一条异常降级路径。
    """


# ---------------------------------------------------------------------------
# 取数窗口工具（P0-1：特征阶段内存爆炸 = 9-30 停摆真因）
# ---------------------------------------------------------------------------
# 生产实证（审计 E §6）：daily_valuation 6,560,728 行；原实现两处都无窗口——
# ① load_valuation_many 整表读进 dict[str, list[dict]] 再转 5,533 个 DataFrame；
# ② _build_ind_state 的 pb 全见行再读一遍成 3 列 DataFrame。单这两步 GB 级常驻，
# 叠加 bars_bulk_map 后逼近 16GB 机器的 commit limit → 9-15/9-16/9-24 MemoryError，
# 9-30 13:02:33 打完 asof 日志、cycle_progress 停在 pct=8 后再无输出。
#
# 硬约束：窗口上界一律取 **asof**（已按数据末日截断的决策时点），
# **禁止 wall-clock today**——凌晨 force 周期 / asof 回退时用 today 会引入未来行
# （未来函数）。asof 已在 FeatureStage.run 里按"数据末日 + 行数<1000 回退"算出。

# 逐日估值加载窗口（自然日）。_add_valuation 只 merge 特征表已有的日期，而
# compute_features 用 min_date=asof-10d 计算、再切片到 asof 当日；pe/pb 走
# ffill 只需一个前置种子。120 天 ≈ 80 交易日，对半月频估值的 ffill 种子绰绰
# 有余（原先无窗口 = 全历史）。
_VALUATION_LOAD_LOOKBACK_DAYS = 120


def _asof_hi(asof) -> str:
    """窗口上界（含当日），必须是 asof —— 防未来函数。"""
    return pd.Timestamp(asof).strftime("%Y-%m-%d")


def _asof_lo(asof, days: int) -> str:
    """窗口下界：asof 往前推 days 个自然日。"""
    return (pd.Timestamp(asof) - pd.Timedelta(days=int(days))).strftime("%Y-%m-%d")


def _valuation_window_years(cfg: dict) -> int:
    """PB 分位窗口年数：cfg.ml.valuation_window_years（缺省 3，非法值回退 3）。"""
    try:
        _y = int((cfg or {}).get("ml", {}).get("valuation_window_years", 3) or 3)
    except (TypeError, ValueError, AttributeError):
        _y = 3
    return _y if _y > 0 else 3


def _load_valuation_window_raw(store, symbols: list[str], dv: str,
                               lo: str, hi: str) -> dict[str, list[dict]]:
    """兜底：store 尚未支持 start/end 时自己拼带窗口的 SQL（分块防变量上限）。"""
    out: dict[str, list[dict]] = {s: [] for s in symbols}
    _chunk = 400
    for _i in range(0, len(symbols), _chunk):
        _cs = symbols[_i:_i + _chunk]
        _ph = ",".join("?" * len(_cs))
        _sql = (f"SELECT * FROM daily_valuation WHERE symbol IN ({_ph}) "
                "AND data_version=? AND trade_date>=? AND trade_date<=?")
        for r in store.query(_sql, list(_cs) + [dv, lo, hi]):
            out.setdefault(r["symbol"], []).append(dict(r))
    return out


def _load_valuation_window(ctx: CycleContext, asof,
                           symbols: Sequence[str] | None = None,
                           ) -> dict[str, list[dict]]:
    """带 [asof-N, asof] 窗口加载逐日估值（P0-1：不再全表进内存）。

    优先调 load_valuation_many(symbols, dv, start=..., end=...)（新签名由
    数据层任务并行落地）；TypeError 说明对方尚未落地 → 本地 SQL 兜底。
    2026-10-28（增量补算）：可选 symbols 只加载缺口股票（复用缓存时避免全市场
    估值读入）；不传 = 旧行为（ctx.universe）。
    """
    _syms = [str(s) for s in (symbols or [])] or list(ctx.universe)
    if not _syms:
        return {}
    _dv = registry.current_data_version()
    _lo = _asof_lo(asof, _VALUATION_LOAD_LOOKBACK_DAYS)
    _hi = _asof_hi(asof)
    try:
        return ctx.store.load_valuation_many(_syms, _dv, start=_lo, end=_hi)
    except TypeError:  # noqa: BLE001
        logger.warning("load_valuation_many 尚不支持 start/end（TypeError），"
                       "改用带窗口的自拼 SQL 兜底（窗口 %s ~ %s）", _lo, _hi)
        return _load_valuation_window_raw(ctx.store, _syms, _dv, _lo, _hi)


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
        _lo = _asof_lo(asof, 130)
        _hi = _asof_hi(asof)
        # 上界=asof（防未来行；asof 回退到上一交易日时库里可能已有"今天"的行）
        # ⚠️ 必须过滤 data_version（2026-10-23 实盘事故）：daily_bar 主键是
        # (symbol, trade_date, data_version)，v1 与 v2（前复权影子版本）会同时
        # 存在同 (symbol, trade_date) 两行 → build_industry_momentum 里的
        # `pivot(index=trade_date, columns=symbol)` 抛
        # "Index contains duplicate entries, cannot reshape" → 该函数被 try/except
        # 吞掉 → f_ind_mom_* 全 NaN（占模型 7.05% gain）而不报错。
        # 训练路径（train.load_bars_many）本来就传了 data_version，只有实盘路径漏了。
        _dv = registry.current_data_version()
        _rows = ctx.store.query(
            "SELECT symbol, trade_date, close FROM daily_bar "
            "WHERE trade_date >= ? AND trade_date <= ? AND symbol != '000300' "
            "AND data_version = ?",
            (_lo, _hi, _dv))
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
    （flow 强度/NEWHIGH 占比/RSI 中位/PB 分位）。查询窗口：
      - daily_bar / fund_flow_daily：近 130 自然日（覆盖 60 日窗口 + 余量）；
      - daily_valuation：近 `ml.valuation_window_years` 年（缺省 3）——PB 250
        日分位在 3 年窗口尾部取值与全历史口径一致（≥500 交易日 > 250）；
      - commodity_daily：全表仅 ~1,391 行（沪铜主力单序列，实测内存可忽略），
        不设下界，仅用 asof 上界裁掉未来行。
    全部窗口上界 = asof（**非 wall-clock today**，防未来函数）。异常返回 None。
    """
    try:
        from aiq.features.pipeline import build_industry_state
        _lo = _asof_lo(asof, 130)
        _hi = _asof_hi(asof)
        # 同 _build_ind_mom：必须过滤 data_version，否则 v1/v2 同键重复行会让
        # build_industry_state 的 pivot 抛错 → f_ind_* 全 NaN（静默降级）。
        _dv = registry.current_data_version()
        _rows = ctx.store.query(
        # 2026-10-26 修复（Codex 选股模型专项复核 P0-1，**训练/实盘不一致**）：
        # 行业资金流强度改为"净流量和/成交额和"后，实盘查询仍只取 close
        # → build_industry_state 拿不到 amount，必然走"用收盘价作分母"的
        # 应急回退；训练侧传完整日线走新公式。同一列在训练与推理中代表
        # 不同量（审计隔离样例：训练 0.01、实盘 8.386，且差值随股价变化）。
            "SELECT symbol, trade_date, close, amount FROM daily_bar "
            "WHERE trade_date >= ? AND trade_date <= ? AND symbol != '000300' "
            "AND data_version = ?",
            (_lo, _hi, _dv))
        if not _rows:
            return None
        _bdf = pd.DataFrame(_rows)
        _cols_bar = ["trade_date", "close"]
        if "amount" in _bdf.columns:
            _cols_bar.append("amount")
        _bars = {s: g[_cols_bar] for s, g in _bdf.groupby("symbol")}
        _ff = pd.DataFrame(ctx.store.query(
            "SELECT trade_date, symbol, main_net, amount FROM fund_flow_daily "
            "WHERE trade_date >= ? AND trade_date <= ?", (_lo, _hi)))
        # P0-1（2026-10-22 审计 E §4）：原查询 `WHERE pb_mrq IS NOT NULL` 无窗口
        # → 生产 6,560,728 行全表进内存（每周期第二次全表拉取，第一处是
        # load_valuation_many）。改为近 3 年窗口：rolling(250, min_periods=120)
        # 在窗口尾部取值与全历史完全一致，只丢窗口头部的 NaN 段（本就不用于当日）。
        _pb_lo = _asof_lo(asof, 365 * _valuation_window_years(ctx.cfg))
        try:
            # 同 daily_bar：daily_valuation 主键也含 data_version，一律显式过滤
            # （2026-10-23 事故：v2 影子行让 pivot 抛 "duplicate entries" 后
            # 整个特征块静默变 NaN）。当前只有 v1 行，但防御性统一。
            _pv = pd.DataFrame(ctx.store.query(
                "SELECT trade_date, symbol, pb_mrq FROM daily_valuation "
                "WHERE pb_mrq IS NOT NULL AND trade_date >= ? AND trade_date <= ? "
                "AND data_version = ?",
                (_pb_lo, _hi, _dv)))
        except Exception:  # noqa: BLE001
            _pv = None
        try:
            # commodity_daily 仅 ~1,391 行（沪铜单序列）→ 不设下界；上界仍用
            # asof 裁掉未来行（asof 回退时库里可能已有更晚的收盘）。
            _cu = pd.DataFrame(ctx.store.query(
                "SELECT trade_date, symbol, close FROM commodity_daily "
                "WHERE trade_date <= ?", (_hi,)))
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


# ---------------------------------------------------------------------------
# 关键输入覆盖率检查（A2，2026-10-27 t1 数据审计 P0-2）
# ---------------------------------------------------------------------------
def _critical_coverage(features: pd.DataFrame | None, cfg: dict | None) -> dict:
    """检查 CRITICAL_COVERAGE_COLS 的覆盖率（纯函数，便于单测）。

    返回 {"threshold": float, "n_rows": int, "coverage": {col: 0~1},
          "bad": {col: 覆盖率 < 阈值}}。
    阈值读 ml.min_critical_coverage（默认 0.5）；是否致命由
    ml.critical_coverage_fatal 在调用方决定（默认 false = 只 ERROR+落 app_state）。
    """
    ml = (cfg or {}).get("ml") or {}
    try:
        thr = float(ml.get("min_critical_coverage", 0.5))
    except (TypeError, ValueError):
        thr = 0.5
    n = int(len(features)) if features is not None else 0
    cov: dict[str, float] = {}
    for _c in CRITICAL_COVERAGE_COLS:
        if n == 0 or features is None or _c not in features.columns:
            cov[_c] = 0.0
        else:
            cov[_c] = float(pd.to_numeric(features[_c], errors="coerce")
                            .notna().mean())
    return {"threshold": thr, "n_rows": n, "coverage": cov,
            "bad": {c: v for c, v in cov.items() if v < thr}}


# ---------------------------------------------------------------------------
# P1 日频特征缓存：稳定宇宙 / 切片（2026-10-28 实盘未命中修复 A）
# ---------------------------------------------------------------------------
# 问题（实盘实测）：缓存键里放"实时快照 universe"→ 快照价格/市值/涨跌停过滤让
# 成员在 2261~2300 间漂移 → 每个周期 key 都变、永不命中（冷跑 940s / 热跑 727s）。
# 修法：缓存按**稳定宇宙**计算 = instrument 在册（status=active）且代码前缀属于
# 当前 profile 的 universe.boards，**不做**价格/市值/快照过滤；命中后按当前
# ctx.universe 切片返回（切片是毫秒级），并保持 ctx.universe 的原始顺序。
# 代价：冷跑计算量从 ~2,261 只升到 ~3,200~3,500 只（+40%），换来后续周期全命中。
def _stable_universe(ctx: CycleContext) -> list[str]:
    """缓存计算用的稳定宇宙（instrument 在册 + profile boards，无快照过滤）。

    兜底：instrument/boards 查不到时退回 ctx.universe（旧行为，保证不空转）；
    ctx.universe 中 instrument 尚未入册的新代码（IPO 当天等）追加在末尾，
    避免"快照有票、缓存没有"导致漏票或永久 miss。
    """
    _cfg = ctx.cfg or {}
    _uni_cfg = _cfg.get("universe") or {}
    _boards = [str(b) for b in (_uni_cfg.get("boards") or [])]
    if _uni_cfg.get("include_main_board"):
        _boards += ["600", "601", "603", "605", "000", "001", "002", "003"]
    _boards = sorted(set(b for b in _boards if b))
    try:
        _rows = ctx.store.query(
            "SELECT symbol FROM instrument WHERE status='active'")
    except Exception as _e:  # noqa: BLE001
        logger.warning("稳定宇宙查询失败（退回当前 universe）: %s", _e)
        return list(ctx.universe)
    if _boards:
        _pref = tuple(_boards)
        _syms = [str(r["symbol"]) for r in _rows
                 if str(r["symbol"])[:3] in _pref]
    else:
        _syms = [str(r["symbol"]) for r in _rows]
    _syms = sorted(set(_syms))
    if not _syms:
        return list(ctx.universe)
    _extra = sorted(set(str(s) for s in ctx.universe) - set(_syms))
    return _syms + _extra


def _slice_to_universe(features: pd.DataFrame | None,
                       universe) -> pd.DataFrame | None:
    """把"稳定宇宙超集"特征帧按当前 ctx.universe 切片（保持 universe 原顺序）。

    命中与未命中两条路径都调用本函数 → 返回帧的行集合/行序/列集完全一致。
    """
    if features is None or features.empty:
        return features
    _wanted = [str(s) for s in (universe or [])]
    if not _wanted:
        return features.iloc[0:0].reset_index(drop=True)
    _ord = {s: i for i, s in enumerate(_wanted)}
    _mask = features["symbol"].astype(str).isin(set(_ord))
    _out = features.loc[_mask].copy()
    # 2026-10-28：symbol/date 统一成 object（便携 dtype）。
    # 原因：pandas 3 的 str dtype 由 pyarrow 支撑，而打包版排除了 pyarrow →
    # 缓存读回后 dtype 变成 object、新算仍是 str，会让"命中 vs 重算"逐位一致性
    # 断言失真，严重时下游按 dtype 分支出错。两条路径都在这里归一。
    for _c in ("symbol", "date"):
        if _c in _out.columns and str(_out[_c].dtype) != "object":
            _out[_c] = _out[_c].astype(object)
    if _out.empty:
        return _out.reset_index(drop=True)
    _out["_univ_ord"] = _out["symbol"].astype(str).map(_ord)
    _out = (_out.sort_values("_univ_ord", kind="mergesort")
            .drop(columns=["_univ_ord"]).reset_index(drop=True))
    return _out


# 冷跑分片大小（2026-10-28 P1b，生产机 16GB）：稳定宇宙 3,194 只全量计算
# 峰值超过旧路径（2,261 只）→ OOM；切 ~700 只/片，逐片算完立即释放，
# 峰值 ≈ 上下文 + 1 片数据（≤ 旧路径）。仅缓存开启时启用（默认关闭保持旧行为）。
_COLD_SHARD_SIZE = 700


def _peak_memory_mb() -> float | None:
    """当前进程**峰值**内存（MB）；Windows=GetProcessMemoryInfo，Linux=VmHWM。"""
    try:
        import os as _os
        if _os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            _c = _PMC()
            _c.cb = ctypes.sizeof(_PMC)
            _h = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(
                    _h, ctypes.byref(_c), _c.cb):
                return float(_c.PeakWorkingSetSize) / (1024.0 * 1024.0)
            return None
        with open("/proc/self/status", "r", encoding="utf-8") as _f:
            for _line in _f:
                if _line.startswith("VmHWM:"):
                    return float(_line.split()[1]) / 1024.0
        return None
    except Exception:  # noqa: BLE001
        try:
            import resource
            return float(resource.getrusage(
                resource.RUSAGE_SELF).ru_maxrss) / 1024.0
        except Exception:  # noqa: BLE001
            return None


def _log_cold_peak_memory(n_shards: int, rows: int) -> None:
    """冷跑结束打印峰值内存（2026-10-28 P1b：证明 ≤ 旧路径 / 定位 OOM）。"""
    _peak = _peak_memory_mb()
    if _peak is None:
        logger.info("冷跑峰值内存 未知（分片 %d，行数 %d）", n_shards, rows)
    else:
        logger.info("冷跑峰值内存 %.0f MB（分片 %d，行数 %d）",
                    _peak, n_shards, rows)


def _load_valuation_map(ctx: CycleContext, _asof, syms: Sequence[str],
                        log: bool = False) -> dict[str, pd.DataFrame]:
    """加载 [asof-120d, asof] 估值窗口 → {symbol: DataFrame}（分片/全量共用）。"""
    out: dict[str, pd.DataFrame] = {}
    try:
        _val = _load_valuation_window(ctx, _asof, symbols=list(syms))
        for _sym, _rows in _val.items():
            if not _rows:
                continue
            out[_sym] = pd.DataFrame(
                _rows if isinstance(_rows[0], dict) else [dict(r) for r in _rows])
        if log:
            logger.info("估值窗口加载完成：%d 只（窗口 %s ~ %s）",
                        len(out), _asof_lo(_asof, _VALUATION_LOAD_LOOKBACK_DAYS),
                        _asof_hi(_asof))
    except Exception as _e:  # noqa: BLE001
        logger.warning("估值数据加载失败（估值特征全 NaN）: %s", _e)
    return out


def _compute_features_uncached(ctx: CycleContext, view: PointInTimeView,
                               _asof, feature_version: str,
                               symbols: Sequence[str] | None = None,
                               context: dict | None = None,
                               return_context: bool = False,
                               shard_size: int | None = None,
                               ):
    """特征阶段的全量重计算（P1 缓存未命中时调用；算法与原先逐行一致）。

    2026-10-28（增量补算）：
      * context 非空 = **增量模式**：跳过全市场情绪/市场状态/行业动量/行业状态
        重建，只对缺口股票算特征；市场/行业状态直接复用缓存 payload 的 asof 日
        值（同一 asof + 同一指纹 ⇒ 与全量重算逐位相同）；
      * return_context=True = **冷跑模式**：额外返回 {asof 日的 market_state /
        industry_momentum / industry_state}，随缓存落盘供后续增量补算复用。

    2026-10-28（P1b 内存可控）：shard_size 非空且 symbols 数量大于它时，**冷跑
    分片**：每片 ~shard_size 只调用 compute_features，算完立即 del+gc，峰值
    ≈ 上下文 + 1 片数据（≤ 旧路径 2,261 只水平）。跨截面特征（快照两列）
    不在片内做：分片用 snapshot=None 的 view，合并后统一 _add_snapshot_features
    + _neutralize_snapshot_features 一次 → 与不分片结果逐位一致。
    """
    _asof_iso = pd.Timestamp(_asof).date().isoformat()
    _syms = [str(s) for s in (symbols or [])] or list(ctx.universe)
    # P（2026-10-22 审计 B P0-1）：情绪三表按 as-of 窄窗口读取。
    _sent_lo = (pd.Timestamp(_asof) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    _sent_hi = pd.Timestamp(_asof).strftime("%Y-%m-%d")
    if context:
        # 增量模式：情绪只查缺口股票（10 天窗口从数万行降到几十行）；
        # 市场/行业状态复用缓存（同 asof 同指纹 ⇒ 同值，保证逐位一致）。
        sentiment = load_sentiment_by_date(ctx.store, start=_sent_lo,
                                           end=_sent_hi, symbols=_syms)
        market_state = dict(context.get("market_state") or {})
        ind_mom = dict(context.get("industry_momentum") or {})
        ind_state = dict(context.get("industry_state") or {})
    else:
        sentiment = load_sentiment_by_date(ctx.store, start=_sent_lo, end=_sent_hi)
        # P：市场状态特征（牛熊 regime；实盘宽度/离散度来自历史窗口，as-of）
        from aiq.features.pipeline import (build_market_state,
                                           build_market_state_from_db)
        market_state = build_market_state(
            view.market_index("000300"), sentiment_by_date=sentiment,
            snapshot=None, asof_date=None)
        try:
            _dv_now = registry.current_data_version()
        except Exception:  # noqa: BLE001
            _dv_now = "v1"
        _hist_bd = build_market_state_from_db(
            ctx.store, _dv_now, _asof_iso, lookback_days=45)
        for _d, _rec in _hist_bd.items():
            market_state.setdefault(_d, {}).update(_rec)
        _ms_row = market_state.get(_asof_iso) or {}
        _bd_v = _ms_row.get("breadth")
        _dp_v = _ms_row.get("dispersion")
        if _bd_v is None or _dp_v is None:
            logger.warning("市场状态接线异常：%s 的 breadth/dispersion 缺失"
                           "（历史窗口 %d 天）", _asof_iso, len(_hist_bd))
        else:
            logger.info("市场状态接线: %s breadth=%.4f dispersion=%.5f"
                        "（历史窗口 %d 天）", _asof_iso, _bd_v, _dp_v,
                        len(_hist_bd))
        ind_mom = _build_ind_mom(ctx, _asof)
        ind_state = _build_ind_state(ctx, _asof)
    _industry_map = load_industry_map(ctx.store)
    # P（2026-08-13 估值透传）：实盘加载逐日估值（pe/pb/换手/市值）供特征
    _shard = int(shard_size) if (context is None and shard_size) else 0
    if _shard and len(_syms) > _shard:
        # ---- 冷跑分片（P1b，2026-10-28）----
        _chunks = [_syms[i:i + _shard] for i in range(0, len(_syms), _shard)]
        # 分片用 snapshot=None 的 view：跨截面（快照两列）留到合并后统一做
        _plain_view = PointInTimeView(ctx.store, _asof, view.data_version,
                                      intraday_snapshot=None)
        _parts: list[pd.DataFrame] = []
        for _i, _ch in enumerate(_chunks, 1):
            _val_map = _load_valuation_map(ctx, _asof, _ch)
            _part = compute_features(
                getattr(ctx, "asof", ctx.now), _plain_view, list(_ch),
                feature_version, sentiment_by_date=sentiment,
                industry_map=_industry_map, market_state_by_date=market_state,
                valuation_by_symbol=_val_map,
                industry_momentum_by_date=ind_mom,
                industry_state_by_date=ind_state)
            _parts.append(_part)
            del _part, _val_map
            gc.collect()
            logger.info("冷跑分片 %d/%d 完成（本片 %d 只）",
                        _i, len(_chunks), len(_ch))
        features = (pd.concat(_parts, ignore_index=True)
                    if _parts else pd.DataFrame())
        del _parts
        gc.collect()
        # 合并后统一横截面：先铺原始快照值，再按**全量帧**中性化一次（与不分片同序）
        features = _add_snapshot_features(features, view.snapshot())
        features = _neutralize_snapshot_features(features)
        _log_cold_peak_memory(len(_chunks), len(features))
    else:
        valuation_by_symbol = _load_valuation_map(ctx, _asof, _syms, log=True)
        features = compute_features(getattr(ctx, "asof", ctx.now), view, _syms,
                                    feature_version,
                                    sentiment_by_date=sentiment,
                                    industry_map=_industry_map,
                                    market_state_by_date=market_state,
                                    valuation_by_symbol=valuation_by_symbol,
                                    industry_momentum_by_date=ind_mom,
                                    industry_state_by_date=ind_state)
        if context is None:
            _log_cold_peak_memory(1, len(features))
    if return_context:
        _ctx_out: dict = {
            "market_state": ({_asof_iso: market_state.get(_asof_iso)}
                             if isinstance(market_state, dict)
                             and market_state.get(_asof_iso) is not None else {}),
            "industry_momentum": ({_asof_iso: ind_mom.get(_asof_iso)}
                                  if ind_mom and ind_mom.get(_asof_iso) is not None
                                  else {}),
            "industry_state": ({_asof_iso: ind_state.get(_asof_iso)}
                               if ind_state and ind_state.get(_asof_iso) is not None
                               else {}),
        }
        return features, _ctx_out
    return features


def _cache_gap_limit(universe_size: int) -> int:
    """缓存缺口增量补算阈值：max(10, 1% * |universe|)（2026-10-28 要求）。"""
    try:
        n = int(universe_size)
    except (TypeError, ValueError):
        n = 0
    return max(10, int(round(float(n) * 0.01)))


def _order_stable_frame(frame: pd.DataFrame | None,
                        stable_syms: Sequence[str] | None
                        ) -> pd.DataFrame | None:
    """按稳定宇宙顺序重排行（增量补算 concat 后保持缓存帧的行序契约）。"""
    if frame is None or frame.empty:
        return frame
    _ord = {str(s): i for i, s in enumerate(stable_syms or [])}
    _out = frame.copy()
    _out["_stable_ord"] = _out["symbol"].astype(str).map(_ord).fillna(
        len(_ord) + 1)
    return (_out.sort_values("_stable_ord", kind="mergesort")
            .drop(columns=["_stable_ord"]).reset_index(drop=True))


def _incremental_features(ctx: CycleContext, view: PointInTimeView, _asof,
                          feature_version: str, missing: Sequence[str],
                          context: dict) -> pd.DataFrame:
    """只对缓存缺口股票补算特征（复用冷跑缓存里的 asof 日上下文）。"""
    return _compute_features_uncached(ctx, view, _asof, feature_version,
                                      symbols=list(missing), context=context)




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
        # P1 日频特征缓存（2026-10-27）：原始数据末日（**不**被下面的行数回退
        # 修正）作为缓存键的一部分；回退发生在同一数据末日内，不改变源数据。
        _bars_max_raw = str(_max_date)[:10]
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
        # 2026-10-28：日频特征缓存**默认关闭**（稳定性优先）。
        # 生产机仅 16GB、空闲 3.4GB：缓存按稳定宇宙(3,194)冷跑比旧路径(2,261)多
        # 41% 内存，实测冷跑中途被系统终止（OOM 风险）。等"分块计算 + 冷跑内存
        # 上限"落地并验证后再在 YAML 里打开 ml.live_feature_cache: true。
        _cache_on = bool(((ctx.cfg or {}).get("ml") or {}).get(
            "live_feature_cache", False))
        # ---- P1 日频特征缓存（2026-10-27）：同一 asof 的第 2~4 个盘中周期复用 ----
        # 生产实测：单次 cycle ~8 分钟里 ~6 分钟在特征阶段。asof（上一完整
        # 交易日 15:00）与源表不变时 compute_features 的结果逐位相同；命中即
        # 跳过下面全部重活。**快照特征不缓存**：命中后用当前周期快照重算两列
        # 并重新中性化。任何缓存异常都降级为"未命中重算"（缓存不允许让周期失败）。
        try:
            _dv_live = registry.current_data_version()
        except Exception:  # noqa: BLE001
            _dv_live = "v1"
        # A（2026-10-28 实盘未命中修复）：缓存按**稳定宇宙**计算、命中后按当前
        # ctx.universe 切片。键里放稳定宇宙指纹（instrument+boards），**不含**
        # 实时快照成员——后者每周期的价格/市值过滤会让成员漂移 → 必 miss。
        _stable_syms = _stable_universe(ctx) if _cache_on else list(ctx.universe)
        _stable_fp = live_feature_universe_fp(_stable_syms)
        _cache_key = ""
        _cache_path = None
        _fp = ""
        _t_cache = time.perf_counter()
        features = None
        features_super = None
        _cache_payload = None
        _gap_state = "miss"       # miss / hit / hit_incr / hit_known
        _gap_n = 0
        try:
            if not _cache_on:
                raise _CacheDisabled()   # 配置关闭 → 走下面的全量重算（旧行为）
            # B：指纹窗口化（[asof-N, asof]，N 见 _LIVE_FP_WINDOW_DAYS）；
            # 历史回填/清理窗口外旧行不再让缓存无谓失效。
            _fp = live_feature_fingerprint(ctx.store, _dv_live, asof=_asof)
            _cache_key = live_feature_cache_key(
                _asof, _dv_live, FEATURE_CONTRACT_VERSION, _bars_max_raw,
                _fp, _stable_fp,
                config_fp=str(_valuation_window_years(ctx.cfg)))
            _cache_dir = Path(str(((ctx.cfg or {}).get("paths") or {})
                                  .get("data_dir") or ".")) / "cache"
            _cache_path = live_feature_cache_path(_cache_dir, _cache_key)
            _cache_payload = load_live_feature_cache_payload(
                _cache_path, key=_cache_key)
            if _cache_payload is not None:
                features_super = _cache_payload.get("frame")
        except _CacheDisabled:
            _cache_key, _cache_path = "", None
        except Exception as _e:  # noqa: BLE001
            logger.warning("日频特征缓存检查失败（按未命中重算）: %s", _e)
            _cache_payload, features_super = None, None
        # C（2026-10-28）：命中/未命中日志都打印键分量，便于定位哪个分量变了。
        _comps = (live_feature_cache_components(
            _asof, _dv_live, FEATURE_CONTRACT_VERSION, _bars_max_raw, _fp,
            _stable_fp, str(_valuation_window_years(ctx.cfg)),
            stable_size=len(_stable_syms), universe_size=len(ctx.universe))
            if _cache_on else "cache=off")
        if features_super is not None:
            # 2026-10-28（增量补算）：命中后当前 universe 里可能有缓存没有的票
            # （新上市/尚未入 instrument 等）。缺口 <= max(10, 1%|universe|) 时
            # 只对缺口股票补算（复用缓存 context，不重建全市场上下文）；缺口
            # 过大才回退全量重算。补算结果 concat 回缓存帧（同列序/去重/稳定
            # 宇宙顺序），快照列照旧重算覆盖 → 与全量重算逐位一致。
            _cached_syms = set(features_super["symbol"].astype(str))
            _known_missing = set(str(s) for s in (
                (_cache_payload or {}).get("known_missing") or []))
            _missing = [str(s) for s in ctx.universe
                        if str(s) not in _cached_syms
                        and str(s) not in _known_missing]
            _gap_limit = _cache_gap_limit(len(ctx.universe))
            _ctx_ready = bool((_cache_payload or {}).get("context"))
            if _missing:
                _gap_n = len(_missing)
                if len(_missing) <= _gap_limit and _ctx_ready:
                    _t_inc = time.perf_counter()
                    try:
                        _inc = _incremental_features(
                            ctx, view, _asof, feature_version, _missing,
                            _cache_payload.get("context") or {})
                    except Exception as _e:  # noqa: BLE001
                        logger.warning("增量补算失败（回退全量重算）: %s", _e)
                        _inc = None
                    if _inc is not None and not _inc.empty:
                        # 同列序 + 按 (symbol,date) 去重 + 稳定宇宙顺序
                        _inc = _inc.reindex(columns=features_super.columns)
                        _merged = pd.concat([features_super, _inc],
                                            ignore_index=True)
                        _merged = _merged.drop_duplicates(
                            subset=["symbol", "date"], keep="last")
                        features_super = _order_stable_frame(
                            _merged, _stable_syms)
                        _gap_state = "hit_incr"
                        # 部分缺口补出行、部分仍无行（新上市/无K线）→ 后者记
                        # known_missing，避免下周期再重复补算。
                        _inc_syms = set(_inc["symbol"].astype(str))
                        _still_missing = set(_missing) - _inc_syms
                        _known2 = sorted(_known_missing | _still_missing)
                        _gap_n = len(_inc_syms & set(str(s) for s in ctx.universe))
                        try:
                            save_live_feature_cache(
                                _cache_path, features_super, key=_cache_key,
                                asof=pd.Timestamp(_asof).strftime("%Y-%m-%d"),
                                feature_version=feature_version,
                                context=_cache_payload.get("context"),
                                known_missing=_known2)
                        except Exception as _e:  # noqa: BLE001
                            logger.warning(
                                "增量补算后回写缓存失败（不影响本周期）: %s", _e)
                        logger.info("增量补算完成：缺口 %d 只，补出行 %d 只，"
                                    "仍无行 %d 只（记入 known_missing），耗时 %.2fs",
                                    len(_missing), _gap_n, len(_still_missing),
                                    time.perf_counter() - _t_inc)
                    else:
                        # 补算后仍无行（新上市/无K线）→ 记入 known_missing：
                        # 下次命中直接视为已覆盖，避免每周期重复补算。
                        _known2 = sorted(_known_missing | set(_missing))
                        _gap_state = "hit_known"
                        try:
                            save_live_feature_cache(
                                _cache_path, features_super, key=_cache_key,
                                asof=pd.Timestamp(_asof).strftime("%Y-%m-%d"),
                                feature_version=feature_version,
                                context=_cache_payload.get("context"),
                                known_missing=_known2)
                        except Exception as _e:  # noqa: BLE001
                            logger.warning("known_missing 回写失败: %s", _e)
                        logger.info(
                            "增量补算：缺口 %d 只补算后仍无行（新上市/无K线），"
                            "记入 known_missing（下次直接命中）", len(_missing))
                else:
                    logger.warning(
                        "特征缓存缺口 %d 只 > 阈值 %d（或缓存无 context）→ 全量重算",
                        len(_missing), _gap_limit)
                    features_super = None
        if features_super is not None:
            # 快照特征不进缓存：用本次周期快照在**超集**上覆盖 + 同序中性化，
            # 再切片（与未命中路径完全同序 → 逐位一致）。
            features_super = _add_snapshot_features(
                features_super, view.snapshot())
            features_super = _neutralize_snapshot_features(features_super)
            features = _slice_to_universe(features_super, ctx.universe)
            if features is not None and not features.empty:
                if _gap_state == "hit_incr":
                    logger.info(
                        "特征缓存命中 %d 只 + 增量补算 %d 只：key=%s 耗时=%.2fs | %s",
                        len(features) - _gap_n, _gap_n, _cache_key,
                        time.perf_counter() - _t_cache, _comps)
                else:
                    logger.info(
                        "特征缓存命中 %d 只：key=%s 耗时=%.2fs | %s",
                        len(features), _cache_key,
                        time.perf_counter() - _t_cache, _comps)
            else:
                features = None      # 覆盖不足 → 落到重算
        if features is None:
            _t_compute = time.perf_counter()
            _computed = _compute_features_uncached(
                ctx, view, _asof, feature_version, symbols=_stable_syms,
                return_context=True,
                shard_size=(_COLD_SHARD_SIZE if _cache_on else None))
            if isinstance(_computed, tuple):
                features_super, _ctx_out = _computed
            else:
                features_super, _ctx_out = _computed, None
            _dt_compute = time.perf_counter() - _t_compute
            if features_super is None or features_super.empty:
                raise CycleFatal("特征计算为空")
            if _cache_path is not None:
                try:
                    save_live_feature_cache(
                        _cache_path, features_super, key=_cache_key,
                        asof=pd.Timestamp(_asof).strftime("%Y-%m-%d"),
                        feature_version=feature_version,
                        context=_ctx_out,
                        known_missing=(_cache_payload or {}).get("known_missing"))
                    _n_pruned = prune_live_feature_cache(_cache_path.parent)
                    logger.info(
                        "特征缓存全量重算（缺口 %d 只）：key=%s 耗时=%.2fs 行数=%d"
                        "（写入缓存，清理 %d 份）| %s",
                        _gap_n, _cache_key, _dt_compute, len(features_super),
                        _n_pruned, _comps)
                except Exception as _e:  # noqa: BLE001
                    logger.warning("日频特征缓存写入失败（不影响本周期）: %s", _e)
            else:
                logger.info(
                    "特征缓存全量重算（缺口 %d 只）：key=（缓存不可用）耗时=%.2fs 行数=%d | %s",
                    _gap_n, _dt_compute, len(features_super), _comps)
            features = _slice_to_universe(features_super, ctx.universe)
        if features is None or features.empty:
            raise CycleFatal("特征计算为空（当前宇宙无有效行）")
        # 命中/重算两条路径的 attrs 对齐（gen_feature_version 每次调用不同；
        # 缓存帧与重算帧在 attrs 上也要一致，否则等价性断言会因元数据失败）
        features.attrs["feature_version"] = feature_version
        # ---- 额外因子（缓存后置，**必须与训练路径同口径**）----
        # 训练侧在 compute_features_cached 之后调用 add_extra_factors；推理侧若不做
        # 同样的事，模型里那些列在实盘就是缺失 → lgb_predict 直接失败或全 NaN。
        # 2026-10-23 上线的 cap_log_rep 正是这类列（重建 10 月覆盖 0% 的流通市值）。
        try:
            from aiq.features.extra_factors import add_extra_factors
            features = add_extra_factors(features, ctx.cfg, ctx.store)
        except Exception as _e:  # noqa: BLE001
            logger.warning("额外因子计算失败（模型若依赖这些列，推理将缺列）: %s", _e)
        # ---- 关键输入覆盖率门（A2，2026-10-27 t1 数据审计 P0-2）----
        # 生产实证（2026-10-27）：daily_valuation 当日仅 12/5,524 行 →
        # f_turnover / f_market_cap_log 覆盖率 4.8%（main gain 合计 21.83%）；
        # daily_bar.amount 全 NULL → f_amt_z60/f_amt_z20 覆盖率 0%。这些列随后
        # 被训练均值填充，周期却仍记 ok 并出信号 —— 静默降级。
        # 现在：覆盖率不足 → ERROR + 明细 + 落 app_state('feature_coverage_degraded')；
        # ml.critical_coverage_fatal=true 时才中止周期（默认 false，保交易连续性）。
        _cov = _critical_coverage(features, ctx.cfg)
        if _cov["bad"]:
            _detail = "，".join(f"{c}={v:.1%}" for c, v in _cov["bad"].items())
            logger.error(
                "关键输入列覆盖率不足（阈值 %.0f%%）：%s（共 %d 行）——"
                "这些列将被训练均值填充（A2）。检查 daily_valuation / amount 断供",
                _cov["threshold"] * 100, _detail, _cov["n_rows"])
            try:
                _dstr = pd.Timestamp(getattr(ctx, "asof", ctx.now)) \
                    .strftime("%Y-%m-%d")
                ctx.store.execute(
                    "INSERT OR REPLACE INTO app_state(k, v) VALUES(?, ?)",
                    ("feature_coverage_degraded", f"{_dstr}|{_detail}"))
            except Exception as _e:  # noqa: BLE001
                logger.warning("覆盖率降级状态落库失败: %s", _e)
            if bool(((ctx.cfg or {}).get("ml") or {})
                    .get("critical_coverage_fatal", False)):
                raise CycleFatal(f"关键输入列覆盖率不足：{_detail}")
        ctx.features = features
        ctx.prog("特征", 15, f"特征计算完成（{len(features)} 行）")


# ---------------------------------------------------------------------------
# 5. ML 推理
# ---------------------------------------------------------------------------
