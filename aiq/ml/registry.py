"""模型/数据/特征版本管理。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from aiq.common.timezone import now

DATA_VERSION = "v1"  # 历史数据修正时 bump


def gen_version(prefix: str) -> str:
    return f"{prefix}_{now().strftime('%Y%m%d_%H%M%S')}"


def gen_model_version(profile: str | None = None, store=None) -> str:
    """模型版本号；profile 非空时追加 `_<profile>` 后缀（分轨模型，2026-10-22）。

    例：lgb_20261023_014500（全市场）/ lgb_20261023_014500_star（科创板轨）。
    后缀只表达"这条模型属于哪个轨道"；轨道过滤本身走 model_registry.profile
    （见 SqliteStore.register_model/latest_model），版本号后缀便于人读与日志检索。

    ## 撞车保护（2026-10-23 实测事故）

    时间戳只到**秒**，两个训练进程同一秒启动会得到**完全相同**的版本号 →
    模型文件互相覆盖、注册表行互相覆盖（实测 `star/cv4` 与 `star/dedup` 撞在
    `lgb_20261023_214610_star`）。传入 store 时做存在性检查，撞车则追加 `_2`/`_3`
    **在 profile 后缀之前**，保持 `_star`/`_main` 结尾不变（有下游按后缀判断轨道）。
    不传 store 时行为与改造前完全一致。
    """
    ver = gen_version("lgb")
    tag = f"_{profile}" if profile else ""
    if store is None:
        return f"{ver}{tag}"
    cand, i = ver, 1
    while True:
        full = f"{cand}{tag}"
        try:
            hit = store.query_one(
                "SELECT 1 AS x FROM model_registry WHERE model_version=?", (full,))
        except Exception:  # noqa: BLE001
            return full
        if not hit:
            return full
        i += 1
        cand = f"{ver}_{i}"


def gen_run_id() -> str:
    return gen_version("bt")


def gen_cycle_id() -> str:
    # 时间戳 + uuid 后缀，避免同刻多次触发（手动连跑/misfire）撞 cycle_log UNIQUE 约束
    import uuid
    return f"cyc_{now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"


def gen_feature_version() -> str:
    return gen_version("feat")


def current_data_version() -> str:
    """当前使用的日线数据版本（2026-10-23 起可切换）。

    背景：`daily_bar` 历史上混装两种复权基（东财前复权 + 新浪不复权，2026-08 起
    切换），实测 93% 的 |日收益|>50% 跳变落在源切换点。修复方式是重建一份**统一
    前复权**的影子版本（`baostock`，adjustflag=2）写成 `data_version='v2'`，
    验证通过后把这里切到 v2 —— 旧 v1 原样保留，可随时切回。

    优先级：环境变量 `AIQ_DATA_VERSION` > 配置 `paths.data_version` > 常量默认。
    """
    import os
    _env = os.environ.get("AIQ_DATA_VERSION")
    if _env:
        return str(_env)
    try:
        from aiq.config import load_config
        _v = (load_config().get("paths") or {}).get("data_version")
        if _v:
            return str(_v)
    except Exception:  # noqa: BLE001
        pass
    return DATA_VERSION


def resolve_model_path(stored_path: str | None, data_dir: str | None = None) -> str | None:
    """模型路径兜底：注册表存的是绝对路径，换机器/便携包后可能不存在。
    按 ①原路径 ②data_dir/models/同名 ③data_dir 相对解析 依次尝试。"""
    if not stored_path:
        return None
    p = Path(stored_path)
    if p.exists():
        return str(p)
    if data_dir:
        for cand in (Path(data_dir) / "models" / p.name,
                     Path(data_dir) / p.name,
                     (Path(data_dir) / p).resolve()):
            if cand.exists():
                return str(cand)
    return stored_path


def recent_ic_weights(store, versions: list[str], lookback_days: int = 20,
                      horizon: int = 5, min_days: int = 5,
                      eps: float = 0.01) -> dict[str, float]:
    """按近期已实现 OOS 截面 rank IC 计算集成成员权重（M3，2026-08-21）。

    对每个 model_version：取 prediction 表最近 lookback_days 个预测日，
    连接 daily_bar 计算 horizon 交易日前向收益，逐日 spearman 后取均值。
    权重 ∝ max(IC, 0) + eps（负 IC 成员压到地板而非归零——保留集成多样性），
    归一化到和为 1。

    返回 {version: weight}；无任何成员可计算时返回 {}（调用方回退等权）。
    纯只读查询，任何异常由调用方兜底。
    """
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr

    versions = [str(v) for v in versions if v]
    if len(versions) < 2:
        return {}
    ph = ",".join("?" * len(versions))
    rows = store.query(
        f"SELECT model_version, date, symbol, score FROM prediction "
        f"WHERE model_version IN ({ph}) ORDER BY date", versions)
    if not rows:
        return {}
    pred = pd.DataFrame(rows)
    # 每个成员取最近 lookback_days 个预测日
    keep = []
    for v, g in pred.groupby("model_version"):
        days = sorted(g["date"].unique())[-lookback_days:]
        keep.append(g[g["date"].isin(days)])
    pred = pd.concat(keep, ignore_index=True)

    # 前向收益：交易日序 → t+horizon 收盘价
    all_dates = sorted(set(pred["date"]))
    # store.query 返回列名字典行（非元组），取值必须用列名
    cal = [r["trade_date"] for r in store.query(
        "SELECT DISTINCT trade_date FROM daily_bar WHERE trade_date >= ? "
        "ORDER BY trade_date", (all_dates[0],))]
    idx_of = {d: i for i, d in enumerate(cal)}
    fwd_of = {}
    for d in all_dates:
        i = idx_of.get(d)
        if i is not None and i + horizon < len(cal):
            fwd_of[d] = cal[i + horizon]
    if not fwd_of:
        return {}
    syms = set(pred["symbol"])
    lo, hi = min(all_dates), max(fwd_of.values())
    close_rows = store.query(
        "SELECT symbol, trade_date, close FROM daily_bar "
        "WHERE trade_date BETWEEN ? AND ? AND data_version = ?",
        (lo, hi, current_data_version()))
    close = {(r["symbol"], r["trade_date"]): r["close"] for r in close_rows}

    def _fwd_ret(sym: str, d: str):
        c0 = close.get((sym, d))
        f = fwd_of.get(d)
        c1 = close.get((sym, f)) if f else None
        try:
            if c0 and c1 and float(c0) > 0:
                return float(c1) / float(c0) - 1.0
        except (TypeError, ValueError):
            return None
        return None

    ics: dict[str, list[float]] = {}
    for (v, d), g in pred.groupby(["model_version", "date"]):
        if d not in fwd_of:
            continue
        pairs = [(float(s), _fwd_ret(sym, d)) for sym, s in zip(g["symbol"], g["score"])]
        pairs = [(a, b) for a, b in pairs if b is not None]
        if len(pairs) < 10:
            continue
        ic, _ = spearmanr([a for a, _ in pairs], [b for _, b in pairs])
        if np.isfinite(ic):
            ics.setdefault(v, []).append(float(ic))

    computable = {v: sum(v_) / len(v_) for v, v_ in ics.items() if len(v_) >= min_days}
    if not computable:
        return {}
    med = float(np.median(list(computable.values())))
    raw = {}
    for v in versions:
        ic = computable.get(v)
        raw[v] = max(ic, 0.0) + eps if ic is not None else max(med, 0.0) + eps
    total = sum(raw.values())
    return {v: w / total for v, w in raw.items()}
