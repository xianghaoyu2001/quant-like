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
def model_target_col(store: SqliteStore, model_version: str) -> str:
    """从模型注册的 metrics 里读训练目标列（标签定义的单点，P1-3/P0-4）。

    08-26 起训练目标从 `ret_fwd_excess`（全市场去均值）切到
    `ret_fwd_ind_neutral`（行业内去均值）。IC 漂移监控若仍用超额收益口径，
    会把行业 beta 当噪声稀释 IC（≈低估 12%：sqrt(0.78)）→ 阈值被卡在被低估
    的量上 → 假触发重训。目标列读不到（旧模型/无注册）时回退超额收益，与旧
    行为一致。
    """
    try:
        row = store.query_one(
            "SELECT metrics_json FROM model_registry WHERE model_version=?",
            (model_version,))
        if row and row.get("metrics_json"):
            import json as _json
            m = _json.loads(row["metrics_json"]) or {}
            tgt = m.get("target_col")
            if tgt:
                return str(tgt)
    except Exception as e:  # noqa: BLE001
        logger.warning("模型目标列读取失败（回退 ret_fwd_excess）: %s", e)
    return "ret_fwd_excess"


def _industry_by_symbol(store: SqliteStore) -> dict[str, str]:
    """symbol → 行业名（只读本地 instrument 表，绝不触发网络抓取）。

    IC 监控按与训练相同的 (date, industry) 口径去均值需要行业映射；直接用
    instrument.industry（训练侧 f_industry_code 即由该表编码而来）。表为空
    （未灌行业）时返回 {}，调用方回退全市场去均值并打警告。
    """
    try:
        rows = store.query(
            "SELECT symbol, industry FROM instrument "
            "WHERE industry IS NOT NULL AND industry!=''")
        return {str(r["symbol"]): str(r["industry"]) for r in rows}
    except Exception as e:  # noqa: BLE001
        logger.warning("行业映射读取失败（回退全市场去均值）: %s", e)
        return {}


def compute_ic(store: SqliteStore, model_version: str, label_h: int = 5,
               window_days: int = 30, target_col: str | None = None) -> dict | None:
    """预测分 vs 已实现**与训练同源**前向收益的 Spearman 秩相关（近 window_days 日）。

    target_col 缺省时从模型注册的 metrics 里读（`model_target_col`）：
    - `ret_fwd_ind_neutral`：按 (date, industry) 行业内去均值（08-26 起的训练目标）
    - 其他（含旧模型的 `ret_fwd_excess`）：按当日全市场等权去均值（旧口径）
    P1-3（2026-10-22）：旧实现恒用全市场超额收益，与行业中性训练目标不同源，
    系统性低估约 12% → 假触发重训。
    返回 {ic_mean, ic_std, icir, n_days, target_col}；样本不足返回 None。
    """
    if target_col is None:
        target_col = model_target_col(store, model_version)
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
    # P1-3：行业中性目标需要 symbol→行业（只读 instrument，不联网）
    _ind_map = (_industry_by_symbol(store)
                if target_col == "ret_fwd_ind_neutral" else {})
    if target_col == "ret_fwd_ind_neutral" and not _ind_map:
        logger.warning("行业映射为空，IC 监控回退全市场去均值（与训练口径不一致）")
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
            # P（2026-10-23 跨版本修复）：tdates 是 datetime64[ns]（见
            # labels.forward_returns: `pd.to_datetime(...).values`），而 r["date"]
            # 是 pandas Timestamp。**numpy 1.26 下**
            # `np.searchsorted(datetime64, Timestamp)` 会抛
            # TypeError: '<' not supported between 'int' and 'Timestamp'；
            # numpy 2.x / pandas 3.x 下侥幸通过 —— 也就是说本机（numpy 2.5）
            # 把这个问题掩盖了，服务器（numpy 1.26）才暴露。显式转 datetime64。
            _qd = np.datetime64(pd.Timestamp(r["date"]).to_datetime64())
            pos = int(np.searchsorted(tdates, _qd, side="right")) - 1
            if pos < 0 or pos >= len(trets) or np.isnan(trets[pos]):
                continue
            realized[r["symbol"]] = float(trets[pos])
        if len(realized) < 20:
            continue
        rr = pd.Series(realized)
        if target_col == "ret_fwd_ind_neutral" and _ind_map:
            # 与标签生成一致：按 (当日, 行业) 组内去均值（残差=个股相对行业 alpha）
            _ind = pd.Series([_ind_map.get(s, "未知") for s in rr.index], index=rr.index)
            rr = rr - rr.groupby(_ind).transform("mean")
        else:
            # 旧口径：减当日全市场等权均值（ret_fwd_excess）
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
    return {"ic_mean": ic_mean, "ic_std": ic_std, "icir": icir,
            "n_days": len(ics), "target_col": target_col}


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
