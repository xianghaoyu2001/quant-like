"""信号聚合权重自动校准（P1-2.7）。

从 scripts/calibrate_weights.py 抽取核心为包内函数，供调度器月度任务
自动执行并把结果写入 app_state（带护栏：每分量 clamp [0.15, 0.55]）。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

logger = logging.getLogger(__name__)

COMPONENTS = ("ml_score", "news_score", "agent_sig")
# 护栏：分量权重允许范围
WEIGHT_MIN = 0.15
WEIGHT_MAX = 0.55


def calibrate(store, cfg: dict, days: int = 90, label_h: int = 5) -> dict | None:
    """返回 {ic: {分量: 平均IC}, weights: {分量: 建议权重}, n_signals, n_days}。"""
    from aiq.common.timezone import now
    from aiq.signals.aggregator import ACTION_SCORE
    from aiq.ml import registry
    since = (now() - pd.Timedelta(days=days)).isoformat()
    signals = store.query(
        "SELECT cycle_id, ts, symbol, ml_score, news_score "
        "FROM signal WHERE ts>=?", (since,))
    if not signals:
        return None
    sdf = pd.DataFrame(signals)
    verdicts = store.query(
        "SELECT cycle_id, symbol, action, conviction FROM agent_verdict")
    if verdicts:
        sdf = sdf.merge(pd.DataFrame(verdicts), on=["cycle_id", "symbol"],
                        suffixes=("", "_agent"), how="left")
        sdf["agent_sig"] = (sdf["action"].map(ACTION_SCORE).fillna(0.0)
                            * sdf["conviction"].fillna(0.0))
    else:
        sdf["agent_sig"] = 0.0
    sdf["dstr"] = sdf["ts"].str[:10]

    dv = registry.current_data_version()
    dates = sorted(sdf["dstr"].unique())
    lo = (pd.Timestamp(min(dates)) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    hi = (pd.Timestamp(max(dates)) + pd.Timedelta(days=label_h * 2 + 10)).strftime("%Y-%m-%d")
    bars = pd.DataFrame(store.query(
        "SELECT symbol, trade_date, close FROM daily_bar "
        "WHERE data_version=? AND trade_date>=? AND trade_date<=?",
        (dv, lo, hi)))
    if bars.empty:
        return None
    bars["trade_date"] = pd.to_datetime(bars["trade_date"])
    groups = {sym: (g["trade_date"].to_numpy(), g["close"].to_numpy())
              for sym, g in bars.groupby("symbol", sort=False)}

    ics: dict[str, list[float]] = {c: [] for c in COMPONENTS}
    for d in dates:
        sub = sdf[sdf["dstr"] == d]
        if len(sub) < 20:
            continue
        realized = {}
        for _, r in sub.iterrows():
            g = groups.get(r["symbol"])
            if g is None:
                continue
            tdates, tcloses = g
            pos = int(np.searchsorted(tdates, pd.Timestamp(d), side="right")) - 1
            if pos < 0 or pos + label_h >= len(tdates):
                continue
            ct = float(tcloses[pos])
            realized[r["symbol"]] = float(tcloses[pos + label_h]) / ct - 1.0
        if len(realized) < 20:
            continue
        rr = pd.Series(realized)
        rr = rr - rr.mean()                       # 超额收益口径
        # P（2026-08-07 HuntSignals）：signal 表同日多周期（默认 30 分钟间隔
        # 每天 8 批）→ 同 symbol 重复行，set_index 后 reindex 抛 duplicate labels
        # 异常 → 月度权重校准作业恒失败（被 jobs 裸 except 吞掉）。取当日最后
        # 一个周期（ts 最大）的行去重。
        sub = sub.sort_values("ts").groupby("symbol", sort=False).tail(1)
        for c in COMPONENTS:
            ss = sub.set_index("symbol")[c].reindex(rr.index)
            mask = ss.notna() & rr.notna() & (ss.abs() > 1e-12)
            if mask.sum() < 20:
                continue
            ic, _ = spearmanr(ss[mask], rr[mask])
            if not np.isnan(ic):
                ics[c].append(ic)

    ic_mean = {c: float(np.mean(v)) if v else 0.0 for c, v in ics.items()}
    pos_ic = {c: max(v, 0.0) for c, v in ic_mean.items()}
    total = sum(pos_ic.values())
    # P（2026-08-04 审计 C8）：剔除 IC≤0 分量——旧实现保留 0 值键，clamp 时
    # 0 被保底到 0.15 复活（负预测力信号常驻 ~18% 权重）。仅在正 IC 分量间分配。
    weights = {c: round(v / total, 3) for c, v in pos_ic.items()
               if v > 0} if total > 0 else {}
    return {"ic": ic_mean, "weights": weights,
            "n_signals": int(len(sdf)), "n_days": len(dates)}


def clamp_weights(weights: dict[str, float]) -> dict[str, float]:
    """护栏：clamp [WEIGHT_MIN, WEIGHT_MAX] 后归一化（和为 1）。

    P（2026-08-04 审计 C8）：迭代 2 轮 clip→norm——单轮归一化会把
    {0.55,0.15,0.15} 放大成 {0.647,0.176,0.176}（ml 击穿 0.55 上限）；
    迭代后收敛到上限内。
    """
    if not weights:
        return {}
    out = {c: float(np.clip(w, WEIGHT_MIN, WEIGHT_MAX))
           for c, w in weights.items()}
    for _ in range(2):
        s = sum(out.values())
        if s <= 0:
            return {}
        out = {c: float(np.clip(w / s, WEIGHT_MIN, WEIGHT_MAX))
               for c, w in out.items()}
    s = sum(out.values())
    if s <= 0:
        return {}
    return {c: round(w / s, 4) for c, w in out.items()}


def auto_calibrate(store, cfg: dict, days: int = 90,
                   apply: bool = True) -> dict | None:
    """调度器月度任务：计算三分量 IC 与建议权重，带护栏写入 app_state。

    apply=True 时写入 app_state('signal_weights', JSON) 与
    app_state('signal_weights_date', 日期)；面板可展示，聚合层读取。
    返回校准结果；样本不足返回 None。
    """
    from aiq.common.timezone import now
    res = calibrate(store, cfg, days=days, label_h=int(cfg["ml"]["label_h"]))
    if res is None or not res["weights"]:
        logger.warning("权重校准：样本不足，跳过")
        return None
    clamped = clamp_weights(res["weights"])
    if not clamped:
        return None
    res["weights_clamped"] = clamped
    if apply:
        store.execute("INSERT OR REPLACE INTO app_state(k, v) "
                      "VALUES('signal_weights', ?)",
                      (json.dumps(clamped, ensure_ascii=False),))
        store.execute("INSERT OR REPLACE INTO app_state(k, v) "
                      "VALUES('signal_weights_date', ?)",
                      (now().isoformat(),))
    logger.info("权重自动校准: IC=%s 建议=%s 护栏后=%s",
                {k: round(v, 3) for k, v in res["ic"].items()},
                res["weights"], clamped)
    return res


def current_weights(store) -> dict | None:
    """读取已生效的自动校准权重（app_state）；无则 None。"""
    row = store.query_one("SELECT v FROM app_state WHERE k='signal_weights'")
    if not row or not row["v"]:
        return None
    try:
        return json.loads(row["v"])
    except (ValueError, TypeError):
        return None
