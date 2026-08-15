"""Walk-forward 模型回放（P0-1）——消除回测样本内偏差。

问题：run_offline_backtest 用"当前最新模型"对全部历史打分，而该模型训练
窗口覆盖回测区间 → 样本内回测，收益/Sharpe 全面虚高。

本模块：对每个决策日 T，只允许使用 train_end_date + buffer <= T 的模型
（即"当时已训练完成"的模型），逐日分段预测，与实盘"模型随时间演进"一致。
"""

from __future__ import annotations

import logging
from pathlib import Path
from datetime import datetime, timedelta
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


def _buffer_available(ted: str, date: str, label_h: int, embargo: int = 1) -> bool:
    """train_end_date + embargo 个交易日 <= date？
    P（2026-08-04 审计 B#3）：旧实现推进 label_h+embargo 交易日——模型训练到
    train_end 收盘即可对 train_end+1 决策（T 信号 T+1 开盘成交，特征 as-of T
    收盘），无需等 h 日标签实现；多算的 5~6 个交易日让每个窗口末尾约 6 日
    静默无信号（bt_20260803_230837 实证 timeline=[] 0 信号）。
    日历不可用时回退自然日近似（embargo 日）。"""
    try:
        from aiq.common.calendar import next_trade_date
        avail = next_trade_date(ted, max_days=120)
        for _ in range(embargo - 1):
            avail = next_trade_date(avail, max_days=120)
        return avail.isoformat() <= str(date)[:10]
    except Exception:  # noqa: BLE001
        return pd.Timestamp(ted) + timedelta(days=max(embargo, 1) * 7 / 5) <= pd.Timestamp(date)


def model_for_date(models: list[dict], date: str, buffer: int, label_h: int = 5,
                   allow_future_trained: bool = False) -> dict | None:
    """返回 date 当日可用的最新模型（train_end_date + buffer <= date 且训练时间 <= date）。

    models 需按 trained_at 升序。返回 None 表示该日无可用模型（信号缺失）。
    buffer: 自然日近似（兼容旧调用）；精确判定走 _buffer_available（交易日历）。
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
        if _buffer_available(ted, date, label_h)                 and (allow_future_trained or tr_at <= date):
            best = m
    return best



def model_for_date_regime(models: list[dict], date: str, buffer: int,
                          label_h: int = 5, allow_future_trained: bool = False,
                          regime: str | None = None) -> dict | None:
    """按 regime 选择 date 当日可用的最新模型（walk-forward 用）。

    - regime in ("bull", "bear")：优先对应 regime 子模型；缺失时回退全量模型（regime IS NULL）。
    - regime is None（或 "full"/"neutral"）：只用全量模型。
    与实盘 MlStage 的选择语义一致：neutral 用全量、bull/bear 用专门模型。
    """
    requested = None if regime in (None, "neutral", "full") else regime

    def _latest(candidates: list[dict]) -> dict | None:
        return model_for_date(candidates, date, buffer, label_h=label_h,
                              allow_future_trained=allow_future_trained)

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
                         allow_future_trained: bool = False
                         ) -> tuple[pd.DataFrame, list[dict]]:
    """逐决策日使用"当时最新模型"预测，返回 (带 score 列的 features, 时间线)。

    features 必须含 date（YYYY-MM-DD）与 symbol 列。时间线记录每个日期段
    使用的模型版本，供回测落库追溯。
    """
    if not models:
        raise RuntimeError("无已注册模型，无法做 walk-forward 回测")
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
                               allow_future_trained=allow_future_trained)
        else:
            m = model_for_date_regime(models, dstr, buffer, label_h=label_h,
                                      # allow_future passed on next line
                                      regime=regime,
                          allow_future_trained=allow_future_trained)
        if m is None:
            logger.info("walk-forward: %s 无可用模型（首个模型之前），该日无信号", dstr)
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
