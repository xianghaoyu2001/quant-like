"""自动化：自训练触发（IC 漂移监控）、暂停/恢复、频率配置。"""

from __future__ import annotations

import logging
from datetime import timedelta

import numpy as np
import pandas as pd

from aiq.common.timezone import now
from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore
from aiq.ml import registry

logger = logging.getLogger(__name__)


# ---------------- 暂停/恢复 ----------------
def _pause_marker() -> "Path":
    """暂停标记文件路径（shell 守护脚本可读的运行状态单一事实源）。

    P（2026-09-16 巡检告警根治）：暂停此前只写 DB(app_state.paused)，而
    check_system.ps1 等 PowerShell 守护读不到 DB → 用户在面板/CLI 暂停后，
    告警仍按 cycle_progress 的陈旧 error 每分钟重复发信（用户实证"暂停也
    一直邮件轰炸"）。set_paused 同步维护该标记文件，shell 侧据此静默。
    """
    from pathlib import Path
    cfg = load_config()
    return Path(cfg["paths"]["data_dir"]) / ".aiq_paused"


def set_paused(store: SqliteStore, paused: bool) -> None:
    store.execute("INSERT OR REPLACE INTO app_state(k, v) VALUES('paused', ?)", (str(int(paused)),))
    # 同步 shell 可读标记（写失败不影响 DB 语义——暂停主状态仍在 DB）
    try:
        mk = _pause_marker()
        if paused:
            mk.parent.mkdir(parents=True, exist_ok=True)
            mk.write_text("paused\n", encoding="utf-8")
        else:
            mk.unlink(missing_ok=True)
    except Exception as e:  # noqa: BLE001
        logger.warning("暂停标记文件写入失败（shell 守护可能仍告警）: %s", e)


def is_paused(store: SqliteStore) -> bool:
    row = store.query_one("SELECT v FROM app_state WHERE k='paused'")
    return bool(row and row["v"] == "1")


# ---------------- IC 漂移监控（自训练触发） ----------------
def compute_ic(store: SqliteStore, model_version: str, label_h: int = 5,
               window_days: int = 30) -> dict | None:
    """预测分 vs 已实现超额前向收益的 Spearman 秩相关（近 window_days 个交易日）。

    超额收益 = 个股前向收益 - 当日全市场等权均值（与训练目标 ret_fwd_excess
    口径一致，P0-7）。返回 {ic_mean, ic_std, icir, n_days}；样本不足返回 None。
    """
    nrow = store.query_one(
        "SELECT COUNT(*) AS n FROM prediction WHERE model_version=?", (model_version,))
    if not nrow or int(nrow["n"]) < 200:
        return None
    # 该模型全部预测日期（走新索引 prediction(model_version,date)，轻量）
    drows = store.query(
        "SELECT DISTINCT date FROM prediction WHERE model_version=? ORDER BY date",
        (model_version,))
    all_dates = sorted(str(r["date"])[:10] for r in drows)
    dates = all_dates[-window_days:] if len(all_dates) > window_days else all_dates
    preds = store.query(
        "SELECT symbol, date, score FROM prediction WHERE model_version=? AND date>=? "
        "ORDER BY date",
        (model_version, dates[0]))
    if len(preds) < 200:
        return None
    p = pd.DataFrame(preds)
    p["date"] = pd.to_datetime(p["date"])
    p["dstr"] = p["date"].dt.strftime("%Y-%m-%d")
    p = p[p["dstr"].isin(dates)]
    if p.empty:
        return None
    # 性能：daily_bar 500 万+ 行时，原逐日 symbol IN(数千) 查询会全表扫（单日 13s+，
    # 且逐股 DataFrame 过滤是分钟级）。改为：symbol 分块（走 idx_daily_bar_sym_date 索引）
    # + 决策窗口前后取日线一次，再用 searchsorted 定位，语义与原实现一致。
    lo = (pd.Timestamp(min(dates)) - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    hi = (pd.Timestamp(max(dates)) + pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    symbols = sorted(p["symbol"].unique())
    rows: list[dict] = []
    ver = registry.current_data_version()
    for i in range(0, len(symbols), 300):
        ch = symbols[i:i + 300]
        rows += store.query(
            "SELECT symbol, trade_date, open, close FROM daily_bar WHERE data_version=? "
            "AND symbol IN (%s) AND trade_date>=? AND trade_date<=?" % ",".join("?" * len(ch)),
            (ver, *ch, lo, hi))
    bars = pd.DataFrame(rows)
    if bars.empty:
        return None
    bars["trade_date"] = pd.to_datetime(bars["trade_date"])
    # P（重写）：前向收益口径单点化——由 aiq.ml.labels.forward_returns 提供
    # （旧实现逐股 searchsorted 复制标签口径，两处易漂移）
    from aiq.ml.labels import forward_returns
    bars_by_symbol = {sym: g for sym, g in bars.groupby("symbol", sort=False)}
    sym_bars = forward_returns(bars_by_symbol, label_h, cost_rate=0.0)
    ics = []
    for d in dates:
        sub = p[p["dstr"] == d]
        if len(sub) < 20:
            continue
        realized = {}
        for _, r in sub.iterrows():
            g = sym_bars.get(r["symbol"])
            if g is None:
                continue
            tdates, trets, _v = g
            pos = int(np.searchsorted(tdates, r["date"], side="right")) - 1
            if pos < 0 or pos >= len(trets) or np.isnan(trets[pos]):
                continue
            realized[r["symbol"]] = float(trets[pos])
        if len(realized) < 20:
            continue
        rr = pd.Series(realized)
        # 超额收益：减当日全市场等权均值（与训练目标 ret_fwd_excess 语义一致，
        # 避免市场 beta 污染 IC，P0-7）
        rr = rr - rr.mean()
        ss = sub.set_index("symbol")["score"].reindex(rr.index)
        mask = ss.notna() & rr.notna()
        if mask.sum() < 20:
            continue
        from scipy.stats import spearmanr
        ic, _ = spearmanr(ss[mask], rr[mask])
        if not np.isnan(ic):
            ics.append(ic)
    if not ics:
        return None
    ic_mean = float(np.mean(ics))
    ic_std = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
    icir = ic_mean / ic_std if ic_std > 1e-12 else 0.0
    return {"ic_mean": ic_mean, "ic_std": ic_std, "icir": icir, "n_days": len(ics)}


def should_retrain(store: SqliteStore, cfg: dict) -> tuple[bool, str]:
    """自训练触发：IC 漂移低于阈值 / 模型过旧 / 从未训练。"""
    m = store.latest_model("lgb")
    if not m:
        return True, "尚无模型"
    try:
        age_days = (now() - pd.Timestamp(m["trained_at"])).days
    except Exception:  # noqa: BLE001
        age_days = 999
    if age_days > 7:
        return True, f"模型已 {age_days} 天未更新"
    ic = compute_ic(store, m["model_version"], cfg["ml"]["label_h"])
    if ic is None:
        # 分 regime 生产时预测按 bull/bear 模型名落库，全量模型可能样本不足。
        # 依次尝试 bull/bear，避免自训练监控因“看错模型”而失效。
        for _regime in ("bull", "bear"):
            _rm = store.latest_model("lgb", regime=_regime)
            if not _rm:
                continue
            _ic = compute_ic(store, _rm["model_version"], cfg["ml"]["label_h"])
            if _ic is not None:
                ic = _ic
                break
    if ic is None:
        return False, "IC 样本不足，暂不重训"
    thr = cfg["ml"].get("ic_retrain_threshold", 0.02)
    icir_thr = cfg["ml"].get("icir_retrain_threshold", 0.15)
    if ic["ic_mean"] < thr or ic["icir"] < icir_thr:
        return True, (f"IC={ic['ic_mean']:.3f} ICIR={ic['icir']:.2f} "
                      f"低于阈值 {thr}/{icir_thr}")
    return False, f"IC={ic['ic_mean']:.3f} ICIR={ic['icir']:.2f} 正常"


# ---------------- 频率配置 ----------------
def resolve_intraday_times(cfg: dict) -> list[str]:
    """显式 intraday_times 优先；否则按间隔分钟自动生成（9:35-11:30、13:00-14:35，
    跳过午休空档）。"""
    times = cfg["schedule"].get("intraday_times")
    if times:
        return list(times)
    interval = int(cfg["schedule"].get("intraday_interval_minutes", 30))
    out = []
    t = pd.Timestamp("09:35")
    end_am = pd.Timestamp("11:30")
    start_pm = pd.Timestamp("13:00")
    end = pd.Timestamp("14:35")
    while t <= end_am:
        out.append(t.strftime("%H:%M"))
        t += timedelta(minutes=interval)
    t = start_pm
    while t <= end:
        out.append(t.strftime("%H:%M"))
        t += timedelta(minutes=interval)
    return out
