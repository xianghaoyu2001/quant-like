"""Walk-forward 模型回放（P0-1）——消除回测样本内偏差。

问题：run_offline_backtest 用"当前最新模型"对全部历史打分，而该模型训练
窗口覆盖回测区间 → 样本内回测，收益/Sharpe 全面虚高。

本模块：对每个决策日 T，只允许使用 train_end_date + buffer <= T 的模型
（即"当时已训练完成"的模型），逐日分段预测，与实盘"模型随时间演进"一致。

## 2026-10-27 修复（审计 B3 / task-12）：标签成熟缓冲

旧实现 _buffer_available 只要求 train_end + embargo(1) 交易日 <= T，
但模型训练用的前向 h 日标签要到 exit_date = train_end + 1 + h 交易日
才真正实现——于是回测里每个模型仍会去预测"自身训练标签尚未成熟"的区间
（h=20 时实测 56/194 个决策日受影响，评价窗口约 19 天落在训练标签跨度内）。

严格口径（默认）：模型从"训练标签真实终点 + 1 交易日"起才可用：
  - 优先读模型 metrics.label_terminal_date（= 训练样本 max(exit_date)）；
  - 缺失时用 train_end 推进 h+embargo 交易日（= t+1+h 的终点）；
  - 再 +1 交易日 = 最早可决策日。
旧口径（只 embargo 1 日）保留为 backtest.legacy_model_buffer: true，
仅供复现 2026-10-27 之前的回测数字，**不得**用于新的评估结论。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from datetime import timedelta
from typing import Any

import pandas as pd

from aiq.data.sqlite_store import SqliteStore
from aiq.ml import registry

logger = logging.getLogger(__name__)


def buffer_days(label_h: int, embargo: int = 1) -> int:
    """训练截止到可预测的缓冲自然日（近似换算：label_h+embargo 交易日 ×7/5 + 2 天余量）。

    P：精确判定在 model_for_date 中用交易日历推进（next_trade_date），此处
    自然日换算仅作为日历不可用时的回退近似。"""
    return int((label_h + embargo) * 7 / 5) + 2


def advance_trade_days(d: str, n: int, max_days: int = 120) -> str:
    """从 d 起推进 n 个交易日，返回 YYYY-MM-DD。

    审计 B3：标签终点判定需要"推进 h+1 个交易日"（旧实现只推 1 日）。
    交易日历不可用时回退自然日近似 n×7/5（与 buffer_days 同族），
    保证离线/测试环境不因历缺失而崩溃。
    """
    d = str(d)[:10]
    if n <= 0:
        return d
    try:
        from aiq.common.calendar import next_trade_date
        cur = d
        for _ in range(int(n)):
            cur = next_trade_date(cur, max_days=max_days).isoformat()
        return cur
    except Exception:  # noqa: BLE001
        return (pd.Timestamp(d) + timedelta(
            days=int(round(int(n) * 7 / 5)))).strftime("%Y-%m-%d")


def _model_label_terminal(model: dict) -> str | None:
    """读模型记录里的 metrics.label_terminal_date（训练标签真实终点）。

    兼容 metrics 为 dict、metrics_json 为 JSON、或历史脏数据 str(dict)。
    非法/缺失/"unknown" → None（调用方回退 train_end+h 的估算）。
    """
    met: Any = model.get("metrics")
    if not isinstance(met, dict):
        raw = model.get("metrics_json")
        met = {}
        if isinstance(raw, dict):
            met = raw
        elif raw:
            try:
                met = json.loads(raw)
            except Exception:  # noqa: BLE001
                try:
                    import ast
                    met = ast.literal_eval(raw)
                except Exception:  # noqa: BLE001
                    met = {}
    val = str((met or {}).get("label_terminal_date") or "")[:10]
    if len(val) != 10:
        return None
    try:
        pd.Timestamp(val)
    except Exception:  # noqa: BLE001
        return None
    # 2026-10-28：物理自检——标签终点必须晚于特征终点（train_end）。
    # 生产实证：lgb_20261027_133140_main 记的是 2025-06-27，比 train_end
    # 2025-11-20 早 5 个月（旧代码拿 CV 折子集算的错误值）。若信任它，
    # 该模型会被判定"2025-06-30 起可用" → 任何 2025-07~2025-12 起步的回测
    # 都会用"训练标签尚未成熟"的模型做决策 = 前视泄漏。
    # 处理：视为脏元数据 → 返回 None，由调用方回退 train_end+h+embargo 的
    # 保守口径（= 真实标签终点 + 1 日的近似，不会提前可用）。
    ted = str((model or {}).get("train_end_date") or "")[:10]
    if ted and len(ted) == 10 and str(val) <= str(ted):
        logger.warning(
            "模型 %s 的 label_terminal_date=%s 早于 train_end=%s（不可能）→ "
            "视为脏元数据，按 train_end+h+embargo 保守兜底",
            (model or {}).get("model_version"), val, ted)
        return None
    return val


def _buffer_available(ted: str, date: str, label_h: int, embargo: int = 1,
                      legacy: bool = False,
                      label_terminal: str | None = None) -> bool:
    """模型训练标签是否已全部成熟、且可用于 date 决策？

    严格口径（legacy=False，默认，审计 B3）：
      终点 = label_terminal（优先）否则 train_end 推进 h+embargo 交易日；
      最早可用 = 终点 + 1 交易日。
    旧口径（legacy=True）：只要求 train_end + embargo 交易日（复现旧回测）。
    日历不可用时 advance_trade_days 回退自然日近似，行为确定。
    """
    today = str(date)[:10]
    if legacy:
        avail = advance_trade_days(ted, max(embargo, 1))
        return avail <= today
    term = str(label_terminal)[:10] if label_terminal else \
        advance_trade_days(ted, int(label_h) + int(embargo))
    avail = advance_trade_days(term, 1)
    return avail <= today


def legacy_buffer_default() -> bool:
    """读 backtest.legacy_model_buffer（默认 False=严格口径，配置不可用→严格）。

    2026-10-27 审计 B3：旧行为（只等 1 日）复现开关。生产/新评估必须为 False。
    """
    try:
        from aiq.config import load_config
        bt = load_config().get("backtest") or {}
        return bool(bt.get("legacy_model_buffer", False))
    except Exception:  # noqa: BLE001
        return False


def model_for_date(models: list[dict], date: str, buffer: int, label_h: int = 5,
                   allow_future_trained: bool = False,
                   legacy_buffer: bool = False) -> dict | None:
    """返回 date 当日可用的最新模型（训练标签已成熟 + 训练时间 <= date）。

    models 需按 trained_at 升序。返回 None 表示该日无可用模型（信号缺失）。
    buffer: 自然日近似（兼容旧调用，仅文档用途）；精确判定走 _buffer_available。
    legacy_buffer=True：复现 2026-10-27 之前的"只等 embargo 日"口径（审计 B3）。
    allow_future_trained=True（P 2026-08-11）：模型评估回测——刚训好的模型
    trained_at 晚于回测日，但训练数据截止 train_end_date（预测其后无泄漏）；
    实盘模拟语义（tr_at <= date）与 OOS 评估语义冲突，评估模式放开。
    """
    best = None
    d = pd.Timestamp(date)
    for m in models:
        ted = str(m.get("train_end_date") or "")[:10]
        tr_at = str(m.get("trained_at") or "")[:10]
        if not ted:
            continue
        if _buffer_available(ted, date, label_h, legacy=legacy_buffer,
                             label_terminal=_model_label_terminal(m)) \
                and (allow_future_trained or tr_at <= date):
            best = m
    return best


def model_for_date_regime(models: list[dict], date: str, buffer: int,
                          label_h: int = 5, allow_future_trained: bool = False,
                          regime: str | None = None,
                          legacy_buffer: bool = False) -> dict | None:
    """按 regime 选择 date 当日可用的最新模型（walk-forward 用）。

    - regime in ("bull", "bear")：优先对应 regime 子模型；缺失时回退全量模型（regime IS NULL）。
    - regime is None（或 "full"/"neutral"）：只用全量模型。
    与实盘 MlStage 的选择语义一致：neutral 用全量、bull/bear 用专门模型。
    legacy_buffer: 见 model_for_date（审计 B3 复现开关）。
    """
    requested = None if regime in (None, "neutral", "full") else regime

    def _latest(candidates: list[dict]) -> dict | None:
        return model_for_date(candidates, date, buffer, label_h=label_h,
                              allow_future_trained=allow_future_trained,
                              legacy_buffer=legacy_buffer)

    if requested is not None:
        exact = [m for m in models if str(m.get("regime") or "") == requested]
        picked = _latest(exact)
        if picked is not None:
            return picked
    full = [m for m in models if m.get("regime") is None]
    return _latest(full)


def _group_regime(group: pd.DataFrame) -> str | None:
    """从特征分组推导当日 regime；列缺失或全 NaN 时返回 None（兼容旧测试/旧特征）。"""
    if "f_mkt_regime" not in group.columns:
        return None
    vals = pd.to_numeric(group["f_mkt_regime"], errors="coerce").dropna()
    if vals.empty:
        return None
    mode = float(vals.mode(dropna=True).iloc[0])
    return "bull" if mode > 0.5 else ("bear" if mode < -0.5 else "neutral")


def predict_walk_forward(models: list[dict], store: SqliteStore,
                         features: pd.DataFrame, label_h: int,
                         data_dir: str,
                         allow_future_trained: bool = False,
                         legacy_model_buffer: bool | None = None
                         ) -> tuple[pd.DataFrame, list[dict]]:
    """逐决策日使用"当时最新模型"预测，返回 (带 score 列的 features, 时间线)。

    features 必须含 date（YYYY-MM-DD）与 symbol 列。时间线记录每个日期段
    使用的模型版本，供回测落库追溯。
    legacy_model_buffer: None → 读 backtest.legacy_model_buffer（默认 False=严格
    标签缓冲，审计 B3）；显式传入可覆盖（测试/复现用）。
    """
    if not models:
        raise RuntimeError("无已注册模型，无法做 walk-forward 回测")
    _legacy = (legacy_buffer_default() if legacy_model_buffer is None
               else bool(legacy_model_buffer))
    if _legacy:
        logger.warning("walk-forward：legacy_model_buffer=True——只等 embargo 1 日，"
                       "训练标签可能未成熟（仅用于复现旧回测，不得作为新结论依据）")
    buffer = buffer_days(label_h)
    from aiq.ml.lgb_model import predict as lgb_predict
    out = features.copy()
    scores = pd.Series(index=out.index, dtype=float)
    timeline: list[dict] = []
    cur_path: str | None = None
    cur_ver: str | None = None
    seg_start: str | None = None
    prev_dstr: str | None = None
    n_pred = 0
    for d, g in out.groupby("date", sort=True):
        dstr = str(d)[:10]
        has_regime_col = "f_mkt_regime" in out.columns
        regime = _group_regime(g) if has_regime_col else None
        if regime is None and has_regime_col:
            regime = "neutral"
        if regime is None:
            m = model_for_date(models, dstr, buffer, label_h=label_h,
                               allow_future_trained=allow_future_trained,
                               legacy_buffer=_legacy)
        else:
            m = model_for_date_regime(models, dstr, buffer, label_h=label_h,
                                      regime=regime,
                                      allow_future_trained=allow_future_trained,
                                      legacy_buffer=_legacy)
        if m is None:
            logger.info("walk-forward: %s 无可用模型（首个模型之前/标签未成熟），该日无信号", dstr)
            continue
        if m["model_version"] != cur_ver:
            if cur_ver is not None and prev_dstr is not None:
                timeline.append({"model_version": cur_ver,
                                 "start": seg_start, "end": prev_dstr})
            cur_ver = m["model_version"]
            cur_path = registry.resolve_model_path(m["path"], data_dir)
            # P（2026-08-12 ReviewPredictPath P2）：文件缺失 → 显式失败——
            # 原静默剔除整段信号，回测仍"成功"产出（收益曲线缺段）
            if not Path(cur_path).is_file():
                raise RuntimeError(
                    f"模型 {cur_ver} 文件缺失: {cur_path}（拒绝静默缺段）")
            seg_start = dstr
        prev_dstr = dstr
        try:
            s = lgb_predict(cur_path, g)
            scores.loc[g.index] = s.values
            n_pred += len(g)
        except Exception as e:  # noqa: BLE001
            logger.warning("walk-forward: %s 用模型 %s 预测失败: %s", dstr, cur_ver, e)
    if cur_ver is not None:
        timeline.append({"model_version": cur_ver,
                         "start": seg_start, "end": str(out["date"].max())[:10]})
    out["score"] = scores
    # 无可用模型的日期：分数为 NaN，整日剔除（防 rank_normalize 兜底成 0.5 伪信号）
    n_nan = int(out["score"].isna().sum())
    if n_nan:
        out = out[out["score"].notna()].copy()
        logger.warning("walk-forward: %d 行无可用模型分数，已剔除（该时段无信号）", n_nan)
    logger.info("walk-forward 预测完成: %d 行，模型时间线 %d 段", n_pred, len(timeline))
    for t in timeline:
        logger.info("  %s ~ %s → %s", t["start"], t["end"], t["model_version"])
    return out, timeline


def signals_from_scores(features: pd.DataFrame) -> dict[str, list[tuple[str, float]]]:
    """features（含 symbol/date/score）→ {date: [(symbol, score)]}。"""
    signals: dict[str, list[tuple[str, float]]] = {}
    for d, g in features.groupby("date", sort=True):
        signals[str(d)[:10]] = list(zip(g["symbol"], g["score"].astype(float)))
    return signals
