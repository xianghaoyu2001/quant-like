# -*- coding: utf-8 -*-
"""模型 A/B 评估器（同窗口 / 同口径 / 带诚实性护栏）。

## 为什么要有这个脚本

`scripts/evaluate_and_register_profiles.py` 只回答"这个模型能不能过门"，回答不了
"哪个配置更好"：
- `--fast` 缺 25 个上下文列（行业编码/行业动量/行业状态/市场状态/情绪/估值），
  指标是**下界**——比较两个模型时会系统性偏袒"更不依赖上下文特征"的那个；
- `--full` 走 `compute_features_cached` 的全历史后处理，实测 >60 分钟，不能常用；
- 只报 IC，没有十分位单调性 / Top-K 相对中位 alpha / 扣成本后收益；
- 不报两模型的预测相关性 → 两个几乎一样的模型也能"IC 高 0.002 胜出"。

## 本脚本的做法（≤10 分钟/轨，实测见文末）

**特征只重建「评估窗口 + 回看期」**：从特征缓存取基础层（85 列，滚动特征已在缓存
里算好，无需重算）→ 只保留窗口行 → 用 `aiq.features.pipeline` 的**同一批**
`_add_*` 函数把 25 个上下文列合并回来（builder 吃窗口内的全市场日线，as-of 语义
与训练完全一致）。**跳过** `_add_legacy_cross_sectional`——模型列集里没有任何
`f_cs_*`（已核对：107 列 = 缓存 85 + 上下文 25 - 缓存里被模型忽略的 3 个
`f_pe/f_pb/f_market_cap`）。

面板落盘缓存（`data/cache/eval_panel_*.pkl`），第二个模型起复用 → ~20-30 秒。

## 用法

    $env:AIQ_CONFIG='E:\\aiq-portable\\config\\config.yaml'
    $env:AIQ_ENV='E:\\aiq-portable\\.env'

    # 两模型对打（路径 / 相对 models 目录的文件名 / registry 的 model_version 均可）
    python scripts/eval_ab.py --track main --days 100 \\
        --models 20261023_053247_main,lgb_lgb_20261023_053247_main_sel.joblib

    # 真正的样本外：窗口放到模型 train_end 之前 + 声明 OOS 起点，护栏会放行
    python scripts/eval_ab.py --track main --days 60 --end 2026-07-15 \\
        --models 20261023_053247_main,lgb_lgb_20260910_202625.joblib --require-oos

## 输出

窗口/面板 → 护栏四项（样本外 / 同面板 / 缺列 / 预测相关性）→ 指标并排表
→ 判定（净 Top-K alpha 配对 t 为主、ICIR 为辅）→ `--json` 落盘。
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/：统一入口同目录

# 2026-10-27 S2 收敛：成本/可交易过滤/多头净收益/缺列护栏改为**单一实现**引用——
# 本文件不再维护副本。tests/test_eval_audit_fixes.py 直接调用
# apply_tradability_filter / long_net_portfolio，故这两个名字在模块级 re-export。
from eval_model import (apply_tradability_filter, cost_rate_from_cfg,  # noqa: E402
                        guard_missing_cols)
from eval_portfolio import long_net_portfolio  # noqa: E402

# 评估口径常量（改动会改变所有历史结论，务必同步 tests/test_eval_holdout.py）
LOOKBACK_DAYS = 500          # 上下文 builder 的回看自然日（pb_pct 需 250 交易日）
CTX_DAYS = 70                 # 后处理帧在窗口前多留的自然日（估值 ffill 用）
MIN_N = 30                    # 逐日截面最小样本数


# ---------------------------------------------------------------------------
# 路径 / 模型解析
# ---------------------------------------------------------------------------

def resolve_model(spec: str, models_dir: Path, store=None,
                  train_end_override: str | None = None) -> dict:
    """把 spec 解析成 {path, version, train_end, train_end_source}。

    spec 支持：绝对/相对路径、models 目录下的文件名、registry 的 model_version。

    train_end 的取值优先级（越靠前越可信）：
      1. `--train-end` 命令行显式声明（批量实验最可靠：同批模型同一天截止）
      2. registry 精确路径命中
      3. **继承同批部署模型**：`_sel`（选择模型）不注册，但它与同 version 的部署
         模型同批训练，按 version 子串匹配继承。方向是**保守**的——`_sel` 真实
         见过的日期更早，用部署模型的 train_end 只会让护栏判得更严。
      4. 无 → None（护栏报 UNKNOWN，不假装样本外）
    """
    p = Path(spec)
    if p.is_file():
        path = p
    elif (models_dir / spec).is_file():
        path = models_dir / spec
    else:
        # 按 model_version 查 registry
        path = None
        if store is not None:
            row = store.query_one(
                "SELECT path FROM model_registry WHERE model_version=?", (spec,))
            if row and row["path"] and Path(row["path"]).is_file():
                path = Path(row["path"])
        if path is None:
            hits = sorted(glob.glob(str(models_dir / f"*{spec}*.joblib")))
            hits = [h for h in hits if "_seed" not in Path(h).name]
            if len(hits) == 1:
                path = Path(hits[0])
            elif len(hits) > 1:
                raise SystemExit(f"model spec {spec!r} 匹配到多个文件，请写全：{hits}")
            else:
                raise SystemExit(f"找不到模型：{spec}")
    # registry 反查（按规范化绝对路径匹配；失败则按 version 子串继承）
    ver, train_end, src, train_end_reg = None, None, None, None
    rows = []
    if store is not None:
        rows = list(store.query("SELECT model_version, path, train_end_date, trained_at "
                                "FROM model_registry WHERE kind='lgb' ORDER BY trained_at DESC"))
        key = str(path.resolve()).lower()
        for row in rows:
            if row["path"] and str(Path(row["path"]).resolve()).lower() == key:
                ver, train_end = row["model_version"], row["train_end_date"]
                train_end_reg = row["train_end_date"]
                src = "registry"
                break
    stem = path.stem
    if ver is None:
        ver = stem[4:] if stem.startswith("lgb_") else stem
    if train_end is None:
        for row in rows:
            mv = row["model_version"]
            if mv and mv in stem and row["train_end_date"]:
                train_end = row["train_end_date"]
                train_end_reg = row["train_end_date"]
                src = f"inherited:{mv}"
                break
    if train_end_override:
        train_end, src = str(train_end_override)[:10], "cli"
    return {"path": path, "version": ver, "train_end": train_end,
            "train_end_registry": train_end_reg, "train_end_source": src}


# ---------------------------------------------------------------------------
# 面板构建（窗口化，≤10 分钟）
# ---------------------------------------------------------------------------

def _all_trade_dates(store) -> list[str]:
    return [r["trade_date"] for r in store.query(
        "SELECT DISTINCT trade_date FROM daily_bar ORDER BY trade_date")]


def eval_window(all_dates: list[str], days: int, h: int,
                end: str | None = None) -> list[str]:
    """取最近 days 个决策日，且末端留 h 个交易日让前向收益实现。"""
    if end:
        ds = [d for d in all_dates if d <= str(end)[:10]]
    else:
        ds = list(all_dates)
    # 关键 off-by-one：ret_fwd = close_{t+1+h}/open_{t+1}，t 之后需要 h+1 根 bar，
    # 故窗口末端必须再退 h+1 个交易日（旧脚本退 h → 最后一天永远算不出标签，
    # 声明 days=100 实际只有 99 个有效日）。
    need = days + h + 1
    if len(ds) < need:
        raise SystemExit(f"交易日不足：需要 {need}（days+h+1），实际 {len(ds)}（end={end}）")
    return ds[-need:-h - 1]


def _feature_cache_identity(dd: "Path", dv: str) -> tuple[str, str, str, str]:
    """特征缓存身份（文件名 / mtime_ns / 数据指纹 / 短 id）——面板缓存键的组成部分。

    2026-10-29（t4 C3 永久修复）：旧面板缓存键只含 track/days/h/窗口/dv/boards，
    改特征代码后特征缓存键变了、面板键没变 → 静默复用旧面板（F 阶段实测命中
    10-28 的旧面板，差点把 rev3 误判为无效）。把特征缓存身份并入面板键后，
    特征一改/缓存一重建，旧面板必然失配。
    """
    import hashlib as _hashlib
    from aiq.features.pipeline import feature_cache_path
    p = Path(feature_cache_path(str(dd), dv))
    name = p.name
    try:
        mtime = str(p.stat().st_mtime_ns)
    except OSError:
        mtime = "missing"
    try:
        datafp = Path(str(p) + ".datafp").read_text(encoding="utf-8").strip()[:16]
    except Exception:  # noqa: BLE001
        datafp = ""
    short = _hashlib.md5(f"{name}|{mtime}|{datafp}".encode()).hexdigest()[:10]
    return name, mtime, datafp, short


def build_panel(cfg: dict, store, track: str, days: int, *,
                end: str | None = None, lookback_days: int = LOOKBACK_DAYS,
                ctx_days: int = CTX_DAYS, rebuild: bool = False,
                verbose: bool = True) -> dict:
    """构建（或复用缓存）评估面板：特征 + 前向收益 + 二值标签。

    返回 {frame, eval_dates, h, target, raw_target, cost_rate, fingerprint, timings}
    """
    from aiq.features.pipeline import (feature_cache_path, load_sentiment_by_date,
                                       build_industry_momentum, build_industry_state,
                                       build_market_state, postprocess_features)
    from aiq.ml import registry
    from aiq.ml.labels import binary_median_label, make_labels
    from aiq.profiles import profile_spec

    t0 = time.time()
    timings: dict[str, float] = {}
    _last = [t0]

    def tick(name: str) -> None:
        now = time.time()
        timings[name] = round(now - _last[0], 1)
        _last[0] = now
        if verbose:
            print(f"  [{now - t0:6.1f}s] +{timings[name]:5.1f}s  {name}", flush=True)

    dd = Path(cfg["paths"]["data_dir"])
    dv = registry.current_data_version()
    h = int(cfg["ml"]["label_h"])
    bt = cfg["backtest"]
    # S2 收敛：成本口径单一来源（eval_model.cost_rate_from_cfg，≈0.0030）
    cost_rate = cost_rate_from_cfg(cfg)
    spec = profile_spec(cfg, track)
    boards = tuple(str(b) for b in (spec.get("boards") or []))

    # P1-4（2026-10-25 审查，已复核·证实）：标签口径取**本轨 profile 合并后**的值。
    # 早于 fingerprint 计算，因为口径必须进指纹——否则按旧（错误）口径构造的面板
    # 缓存会被直接复用，改完代码评估结论依然失真。
    _label_ind_neutral = bool((spec.get("ml") or {}).get(
        "label_industry_neutral", cfg["ml"].get("label_industry_neutral", True)))

    all_dates = _all_trade_dates(store)
    eval_dates = eval_window(all_dates, days, h, end)
    d0, d1 = eval_dates[0], eval_dates[-1]
    if verbose:
        print(f"轨 {track}（{spec.get('label')}）boards={list(boards)}  "
              f"窗口 {d0} ~ {d1}（{len(eval_dates)} 决策日，h={h}）", flush=True)
        print(f"成本 cost_rate = 2*{bt['commission_rate']} + {bt['stamp_tax_rate']} "
              f"+ 2*{bt['slippage']} = {cost_rate:.5f}", flush=True)

    lookback_start = (pd.Timestamp(d0) - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    ctx_start = (pd.Timestamp(d0) - pd.Timedelta(days=ctx_days)).strftime("%Y-%m-%d")
    # 2026-10-29：面板指纹/缓存键并入特征缓存身份（见 _feature_cache_identity）。
    _fc_name, _fc_mtime, _fc_datafp, _fc_id = _feature_cache_identity(dd, dv)
    fingerprint = {"track": track, "days": days, "h": h, "d0": d0, "d1": d1,
                   "min_n": MIN_N,
                   "feature_cache": _fc_name,
                   "feature_cache_mtime": _fc_mtime,
                   "feature_data_fp": _fc_datafp,
                   "lookback_days": lookback_days, "ctx_days": ctx_days,
                   "data_version": dv, "db_last_date": all_dates[-1],
                   "boards": list(boards),
                   "label_industry_neutral": _label_ind_neutral,
                   # 2026-10-27（审计 A8 / task-12 D6）：买不到过滤进指纹，
                   # 否则旧（无过滤）面板缓存会被复用，评估结论继续失真。
                   "tradability_filter": "entry_limit_up_v1"}
    cache_key = (f"eval_panel_{track}_{days}d_h{h}_lb{lookback_days}"
                 f"_{dv}_{d0}_{d1}_{_fc_id}.pkl")
    cache_path = dd / "cache" / cache_key
    if cache_path.exists() and not rebuild:
        try:
            blob = pd.read_pickle(cache_path)
            if blob.get("fingerprint") == fingerprint:
                if verbose:
                    print(f"  面板复用缓存 {cache_path.name}", flush=True)
                blob["timings"] = {"cached": round(time.time() - t0, 1)}
                return blob
            if verbose:
                print("  缓存指纹不匹配（数据/窗口已变）→ 重建", flush=True)
        except Exception as e:  # noqa: BLE001
            if verbose:
                print(f"  缓存读取失败（重建）: {e}", flush=True)

    # ---- 1) 基础层：只取窗口 ----
    cache = Path(feature_cache_path(str(dd), dv))
    if not cache.exists():
        # 2026-10-29（t4 C1/C3 永久修复）：**不再静默回退旧缓存**。
        # 特征代码改动后新键不存在 = 缓存未刷新；用旧缓存评估会让新特征被
        # 训练均值填充 → 结论系统性失真（F 阶段 rev3 差点因此被误判）。
        import os as _os
        if _os.environ.get("AIQ_EVAL_ALLOW_STALE_FEATURE_CACHE") != "1":
            raise SystemExit(
                f"特征缓存未跟上当前代码：{cache} 不存在。\n"
                f"  改过 aiq/features/** 后缓存键会变，必须先跑一次训练/特征任务刷新缓存；\n"
                f"  如需强行走旧缓存，设 AIQ_EVAL_ALLOW_STALE_FEATURE_CACHE=1（不推荐，结论可能失真）。")
        cands = sorted(glob.glob(str(dd / "cache" / "features_*.pkl")),
                       key=lambda p: Path(p).stat().st_mtime)
        if not cands:
            raise SystemExit("找不到特征缓存：请先跑一次训练或 fetch/特征任务")
        cache = Path(cands[-1])
        import datetime as _dt
        _mt = _dt.datetime.fromtimestamp(cache.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        print(f"  ⚠ AIQ_EVAL_ALLOW_STALE_FEATURE_CACHE=1：沿用最新旧缓存 {cache.name}（mtime {_mt}）——"
              f"结论可能失真", flush=True)
    base = pd.read_pickle(cache)
    base["date"] = base["date"].astype(str)
    base["symbol"] = base["symbol"].astype(str).str.zfill(6)
    n_all = len(base)
    base = base[(base["date"] >= ctx_start) & (base["date"] <= d1)]
    if base.empty:
        raise SystemExit(f"特征缓存不含评估窗口 {d0}~{d1}（缓存可能过期，"
                         f"请先跑训练/特征任务刷新缓存）")
    cache_last = str(base["date"].max())[:10]
    if cache_last < d1:
        raise SystemExit(
            f"特征缓存末日 {cache_last} < 窗口末日 {d1}：缓存过期。\n"
            f"  修复：跑一次训练（会增量刷新缓存）或减小 --days / 指定 --end {cache_last}")
    tick(f"读缓存 {cache.name} {n_all:,}→{len(base):,} 行")

    # ---- 2) 窗口内全市场日线 + 指数 ----
    rows = store.query(
        # 2026-10-27 修复（**评估面板缺 amount 导致行业资金流特征全 NaN**）：
        # 原先只取 open/close，而 build_industry_state 的 f_ind_flow_5/20
        # 需要净流量与成交额**同时有效**（2026-10-27 共同人口修复）——
        # 没有 amount → 该特征在整个评估面板不产出，而生产推理有 amount
        # → 训练/评估/推理三条路径输入不一致。实测 f_ind_flow 测试期 100% NaN。
        "SELECT symbol, trade_date, open, high, low, close, volume, amount, limit_up "
        "FROM daily_bar "
        "WHERE trade_date >= ? AND data_version = ?", (lookback_start, dv))
    bdf = pd.DataFrame(rows)
    del rows
    bdf["trade_date"] = bdf["trade_date"].astype(str)
    bars_all = {s: g[["trade_date", "open", "high", "low", "close", "volume",
                       "amount", "limit_up"]]
                .sort_values("trade_date")
                .reset_index(drop=True) for s, g in bdf.groupby("symbol", sort=False)}
    tick(f"窗口日线 {len(bars_all):,} 只")

    idx = store.load_bars("000300", dv, start=lookback_start)
    index_bars = pd.DataFrame(idx) if idx else None
    if index_bars is not None and not index_bars.empty:
        index_bars["trade_date"] = pd.to_datetime(index_bars["trade_date"])

    from aiq.data.industry import load_industry_map
    industry_map = load_industry_map(store)
    tick(f"行业映射 {len(industry_map)} 只 / {len(set(industry_map.values()))} 行业")

    # ---- 3) 上下文 builder（全市场，窗口内，as-of）----
    ind_mom = build_industry_momentum(bars_all, industry_map)
    tick(f"行业动量 {len(ind_mom)} 日")
    ff = pd.DataFrame(store.query(
        "SELECT trade_date, symbol, main_net, amount FROM fund_flow_daily "
        "WHERE trade_date >= ?", (lookback_start,)))
    pv = pd.DataFrame(store.query(
        # 双版本共存必须按 data_version 过滤：v1/v2 各有一份同内容行时，
        # (trade_date, symbol) 会重复 -> build_industry_state 的 pivot 直接崩
        # （Index contains duplicate entries）。2026-10-25 切 v2 时实测。
        "SELECT trade_date, symbol, pb_mrq FROM daily_valuation "
        "WHERE pb_mrq IS NOT NULL AND trade_date >= ? AND data_version = ?",
        (lookback_start, dv)))
    try:
        cm = pd.DataFrame(store.query(
            "SELECT trade_date, symbol, close FROM commodity_daily "
            "WHERE trade_date >= ?", (lookback_start,)))
    except Exception:  # noqa: BLE001
        cm = None
    ind_state = build_industry_state(bars_all, industry_map, ff, pv, cm)
    del ff, pv, cm
    tick(f"行业状态 {len(ind_state)} 日")
    sentiment = load_sentiment_by_date(store, lookback_start, d1)
    tick(f"情绪快照 {len(sentiment)} 日")
    mkt = build_market_state(index_bars, bars_by_symbol=bars_all,
                            sentiment_by_date=sentiment)
    tick(f"市场状态 {len(mkt)} 日")
    try:
        vrows = store.load_valuation_many(sorted(bars_all.keys()), dv,
                                         start=lookback_start, end=d1)
        val_by_sym = {s: pd.DataFrame(v) for s, v in vrows.items() if v}
    except Exception as e:  # noqa: BLE001
        val_by_sym = {}
        if verbose:
            print(f"  ⚠ 估值读取失败（估值列全 NaN）: {e}", flush=True)
    tick(f"估值逐股 {len(val_by_sym)} 只")

    # ---- 4) 后处理（只对 ctx 窗口帧）——与训练/实时共用同一实现 ----
    # 2026-10-29（t4 C2 结构性修复）：旧实现此处硬编码 _add_* 列表，新增后处理
    # 时必遗漏 → 面板缺列被均值填充 → 新特征被系统性低估。统一调 postprocess_features。
    df = postprocess_features(
        base,
        sentiment_by_date=sentiment,
        industry_map=industry_map,
        industry_momentum_by_date=ind_mom,
        industry_state_by_date=ind_state,
        market_state_by_date=mkt,
        snapshot=None,
        valuation_by_symbol=val_by_sym,
        to_float32=True,
    )
    del base
    tick(f"后处理 {len(df):,} 行 × {df.shape[1]} 列")

    # ---- 5) 评估窗口 + 本轨过滤 + 标签 ----
    df = df[df["date"].isin(eval_dates)]
    if boards:
        df = df[df["symbol"].str[:3].isin(boards)]
    if df.empty:
        raise SystemExit(f"窗口内该轨无特征行（boards={list(boards)}）")
    df = df.copy()
    tick(f"窗口切片 {len(df):,} 行 / {df['symbol'].nunique():,} 只")

    bars_track = {s: bars_all[s] for s in df["symbol"].unique() if s in bars_all}
    lab = make_labels(df, bars_track, h,
                      float(cfg["ml"].get("label_threshold", 0.03)), cost_rate=0.0)
    lab = lab[lab["ret_fwd"].notna()].copy()
    if lab.empty:
        raise SystemExit("窗口内无有效前向收益（缓存末日离窗口太近？）")
    tick(f"标签 {len(lab):,} 行（每日中位 "
         f"{int(lab.groupby('date').size().median())} 只）")

    # ---- 5b) 可交易性过滤：次日一字涨停买不到 → 剔除（审计 A8 / task-12 D6）----
    # 旧面板只看 volume>0/|gap|，会把"开盘即涨停、实盘买不进"的样本算成收益；
    # 与 broker.py 可买判定对齐后，面板 = 实盘可成交集合。口径纳入 fingerprint。
    lab, _trad_stats = apply_tradability_filter(lab, bars_track, verbose=verbose)
    if lab.empty:
        raise SystemExit("买不到过滤后无样本（窗口内全是一字涨停？请检查 limit_up 数据）")
    tick(f"可交易过滤后 {len(lab):,} 行（剔除 {_trad_stats['n_blocked']:,}）")

    # P1-4（2026-10-25 审查 P1-4，已复核·证实）：标签口径必须取**本轨 profile 合并后**
    # 的配置。旧实现只读基础 cfg → star 轨（profile 里 label_industry_neutral=false，
    # 市场中性）被当成行业中性去构造面板 → 所有 star 的 A/B 结论测在错误目标上。
    # spec 在上文已由 profile_spec(cfg, track) 得到，与 train.py 同源。
    lg = _label_ind_neutral
    if lg and "f_industry_code" in lab.columns:
        lab["ret_fwd_ind_neutral"] = (
            lab["ret_fwd_excess"]
            - lab.groupby(["date", "f_industry_code"])["ret_fwd_excess"].transform("mean"))
        target = "ret_fwd_ind_neutral"
    else:
        target = "ret_fwd_excess"
    mg = int((spec.get("ml") or {}).get("label_min_group",
                                       cfg["ml"].get("label_min_group", 5)))
    # 与 lgb_model.py:434 同口径：行业中性 → (日,行业) 分组；市场中性 → 只按日分组
    # （用不存在的哨兵列名实现）。旧实现恒传 "f_industry_code"，把市场中性标签
    # 在二值化这一步又拉回行业相对。
    _ind_col = "f_industry_code" if lg else "__no_industry_group__"
    yb, _thr, minfo = binary_median_label(
        lab, target_col=target, industry_col=_ind_col, min_group_size=mg)
    lab["y_fit"] = yb

    # 面板指纹（两模型"同面板"判定用）
    import hashlib
    syms = sorted(lab["symbol"].unique())
    panel_fp = {"n_rows": int(len(lab)), "n_days": int(lab["date"].nunique()),
                "n_symbols": len(syms),
                "dates_key": f"{lab['date'].min()}~{lab['date'].max()}",
                # sha1 而非 hash()：后者受 PYTHONHASHSEED 影响，跨进程不可复现
                "symbols_key": hashlib.sha1(
                    ",".join(syms).encode()).hexdigest()[:16],
                # P1-4：目标口径进指纹——否则修正后仍会复用按旧（错误）目标
                # 构造的面板缓存，评估结论继续失真。
                "target": target,
                "label_industry_neutral": bool(lg),
                "min_group": int(mg),
                # 2026-10-27（审计 A8 / task-12 D6）：可交易性过滤进面板指纹
                "tradability_filter": "entry_limit_up_v1"}
    blob = {"frame": lab, "eval_dates": eval_dates, "h": h, "target": target,
            "raw_target": "ret_fwd", "cost_rate": cost_rate,
            "tradability": _trad_stats,
            "fingerprint": fingerprint, "panel_fp": panel_fp,
            "label_meta": minfo, "track": track, "boards": list(boards),
            "feature_cache": cache.name,
            "top_k": int((spec.get("signals") or {}).get(
                "top_k_recommend", cfg["signals"].get("top_k_recommend", 5)))}
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        blob_to_save = {k: v for k, v in blob.items()}
        pd.to_pickle(blob_to_save, cache_path)
        if verbose:
            print(f"  面板已缓存 → {cache_path.name}", flush=True)
    except Exception as e:  # noqa: BLE001
        if verbose:
            print(f"  ⚠ 面板缓存写入失败（不影响本次评估）: {e}", flush=True)
    blob["timings"] = timings
    blob["timings"]["total"] = round(time.time() - t0, 1)
    return blob


# ---------------------------------------------------------------------------
# 单模型评估
# ---------------------------------------------------------------------------

def evaluate_model(path: Path, label: str, panel: dict, *,
                   min_n: int = MIN_N, turnover: float = 1.0,
                   k: int | None = None) -> dict:
    """对面板跑一个模型的全部指标。返回可直接 JSON 化的报告。"""
    from aiq.ml import lgb_model
    from aiq.ml.eval_holdout import (apply_cost, daily_cs_ic,
                                    decile_profile, topk_alpha)

    frame = panel["frame"]
    t = time.time()
    art_cols = None
    _art_err: str | None = None
    try:
        rt = lgb_model._load_runtime(str(path))
        art_cols = list(rt.get("cols") or [])
    except Exception as e:  # noqa: BLE001
        _art_err = str(e)[:200]
    pred = lgb_model.predict(path, frame)
    predict_s = round(time.time() - t, 2)
    present = [c for c in frame.columns if c.startswith("f_")]
    # 2026-10-27 S2 收敛：缺列护栏单一实现（eval_model.guard_missing_cols）。
    # 列集不可读 → fail-closed（lower_bound=True → compare_reports 判 INVALID）。
    missing = guard_missing_cols(art_cols, present, error=_art_err)
    kk = int(k if k is not None else panel.get("top_k") or 5)
    d = frame["date"].to_numpy()
    prim = daily_cs_ic(pred, frame[panel["target"]], d, min_n=min_n)
    raw = daily_cs_ic(pred, frame[panel["raw_target"]], d, min_n=min_n)
    # 与 evaluate_and_register_profiles --fast 的 target_col=ret_fwd_excess 同口径
    excess = (daily_cs_ic(pred, frame["ret_fwd_excess"], d, min_n=min_n)
              if "ret_fwd_excess" in frame.columns else {"ic_mean": None})
    dec_p = decile_profile(pred, frame[panel["target"]], d, min_n=min_n)
    dec_r = decile_profile(pred, frame[panel["raw_target"]], d, min_n=min_n)
    tk_p = topk_alpha(pred, frame[panel["target"]], d, k=kk, min_n=min_n)
    tk_r = topk_alpha(pred, frame[panel["raw_target"]], d, k=kk, min_n=min_n)
    for tk, tag in ((tk_r, "raw"), (tk_p, "primary")):
        tk["alpha_mean_net"] = apply_cost(tk["alpha_mean"], panel["cost_rate"], turnover)
        tk["topk_mean_net"] = apply_cost(tk["topk_mean_ret"], panel["cost_rate"], turnover)
    long_net = long_net_portfolio(panel, pred, kk, turnover)   # D9：可交易多头净收益
    return {"label": label, "path": str(path), "k": kk,
            "long_net": long_net,
            "panel_fp": panel["panel_fp"],      # 同面板判定用（每报告自带指纹）
            "_pred": np.asarray(pred, dtype="float64"),
            "target": panel["target"], "raw_target": panel["raw_target"],
            "predict_seconds": predict_s,
            "missing_cols": missing,
            "ic": prim, "ic_raw": raw, "ic_excess": excess,
            "decile": dec_p, "decile_raw": dec_r,
            "topk": tk_p, "topk_raw": tk_r,
            "cost_rate": panel["cost_rate"], "turnover": turnover}


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------

def _f(v, fmt="%.4f", none="—"):
    """格式化（fmt 可为 printf 风格串或 callable）。"""
    if v is None:
        return none
    if callable(fmt):
        try:
            return fmt(v)
        except (TypeError, ValueError):
            return str(v)
    try:
        if isinstance(v, float) and not np.isfinite(v):
            return "±inf" if abs(v) == np.inf else none
        return fmt % v
    except (TypeError, ValueError):
        return str(v)


_PCT0 = lambda v: f"{v:.0%}"      # noqa: E731
_PCT1 = lambda v: f"{v:.1%}"      # noqa: E731
_INT = lambda v: f"{int(v)}"      # noqa: E731


def print_guardrails(g: dict) -> None:
    print("\n" + "=" * 92)
    print("诚实性护栏（不过关的结论不许当证据）")
    print("=" * 92)
    oos = g["oos"]
    print(f"[1] 样本外  : {oos['message']}")
    for m, v in oos["per_model"].items():
        print(f"      {m:<44} train_end={v['train_end'] or '?':<12} → {v['status']}")
    if oos.get("oos_from"):
        print(f"      声明的 OOS 起点 = {oos['oos_from']}；窗口起点 = {oos['eval_start']}")
    pan = g["panel"]
    print(f"[2] 同面板  : {pan['message']}  "
          f"({', '.join(str(v[0]) for v in pan['detail'].values())})")
    print("[3] 缺列下界:")
    for rep in g["reports"]:
        mc = rep["missing_cols"]
        print(f"      {rep['label']:<44} 模型 {mc.get('n_model_cols')} 列 / "
              f"缺 {mc['n_missing']} 列 → {mc['message']}")
        if mc["n_missing"]:
            print(f"        缺列示例: {', '.join(mc['missing'][:8])}")
    if g.get("corr"):
        c = g["corr"]
        print(f"[4] 预测相关: 逐日 Spearman 均值 {_f(c['daily_spearman_mean'], '%.3f')}"
              f"（最差 {_f(c['daily_spearman_min'], '%.3f')}）"
              f"  Top-K 名单重合 {_f(c['topk_overlap_mean'], _PCT0)}"
              f"  rank 平均绝对差 {_f(c['rank_abs_diff_mean'], '%.3f')}"
              f"  → {'**几乎等价，A/B 无意义**' if c['equivalent'] else '可区分'}")


def print_table(reports: list[dict], panel: dict) -> None:
    print("\n" + "=" * 92)
    print(f"指标并排表（目标：{panel['target']} / 毛收益 {panel['raw_target']} / "
          f"k={reports[0]['k']} / min_n={MIN_N} / 成本 {panel['cost_rate']:.5f}"
          f"×{reports[0]['turnover']:.2f}）")
    print("=" * 92)
    labels = [r["label"] for r in reports]
    head = f"{'指标':<30}" + "".join(f"{lb[:26]:>28}" for lb in labels)
    print(head)
    print("-" * len(head))

    def row(name, getter, fmt="%.4f"):
        vals = [getter(r) for r in reports]
        print(f"{name:<30}" + "".join(f"{_f(v, fmt):>28}" for v in vals))

    row("IC 均值（主目标）", lambda r: r["ic"]["ic_mean"])
    row("ICIR（主目标）", lambda r: r["ic"]["icir"], "%.3f")
    row("IC>0 占比", lambda r: r["ic"]["ic_pos_share"], _PCT1)
    row("IC 天数", lambda r: r["ic"]["n_days"], _INT)
    row("IC 均值（毛收益）", lambda r: r["ic_raw"]["ic_mean"])
    row("IC(超额)※与毛收益同秩", lambda r: (r.get("ic_excess") or {}).get("ic_mean"))
    row("十分位单调性（主）", lambda r: r["decile"]["monotonicity"], "%.3f")
    row("多空价差(顶-底, 主)", lambda r: r["decile"]["long_short"], "%.4f")
    row("多空胜率", lambda r: r["decile"]["ls_hit_rate"], _PCT0)
    row("当日中位收益(均值)", lambda r: r["topk"]["median_ret_mean"])
    row("Top-K 组合收益 毛(主)", lambda r: r["topk"]["topk_mean_ret"])
    row("Top-K alpha 毛(主)", lambda r: r["topk"]["alpha_mean"])
    row("**Top-K alpha 净**(主)", lambda r: r["topk"]["alpha_mean_net"])
    row("alpha 单样本 t(主)", lambda r: r["topk"]["alpha_t"], "%.2f")
    row("alpha>0 天数占比", lambda r: r["topk"]["alpha_hit_rate"], _PCT0)
    row("Top-K alpha 净(毛收益)", lambda r: r["topk_raw"]["alpha_mean_net"])
    row("alpha HAC t(主)", lambda r: r["topk"].get("alpha_t_hac"), "%.2f")
    row("十分位单调性（毛）", lambda r: r["decile_raw"]["monotonicity"], "%.3f")
    # D9（审计 A16）：可交易多头净收益（按 h 调仓、扣成本）——直接回答"能不能赚到钱"
    row("多头净收益 累计", lambda r: (r.get("long_net") or {}).get("total_ret"), _PCT1)
    row("多头净收益 年化", lambda r: (r.get("long_net") or {}).get("ann_ret"), _PCT1)
    row("多头净收益 年化波动", lambda r: (r.get("long_net") or {}).get("ann_vol"), _PCT1)
    row("多头净收益 夏普", lambda r: (r.get("long_net") or {}).get("sharpe"), "%.2f")
    row("多头净收益 MDD", lambda r: (r.get("long_net") or {}).get("mdd"), _PCT0)
    print("-" * len(head))
    _trd = panel.get("tradability") or {}
    if _trd:
        print(f"※ 可交易性过滤：剔除次日一字涨停 {_trd.get('n_blocked', 0):,} 行 / "
              f"{_trd.get('n_rows_before', 0):,}（{_trd.get('blocked_share', 0):.3%}），"
              f"口径={_trd.get('source')}")
    print("※ Spearman IC 对\"每日减去同一常数\"免疫 → ret_fwd_excess 与 ret_fwd 的 IC 恒等；")
    print("  唯一会改变排序的目标变换是按 (日,行业) 去均值（主目标），它与原始收益口径不可互换。")
    print("十分位各档均值（主目标，第 1 档=预测最低）：")
    for r in reports:
        bm = r["decile"]["bin_mean"]
        print(f"  {r['label'][:40]:<42}" +
              " ".join(_f(v, "%+.3f") for v in bm))
    print("\n预测耗时：" + ", ".join(
        f"{r['label'][:28]}={r['predict_seconds']}s" for r in reports))


def main() -> int:
    ap = argparse.ArgumentParser(
        description="模型 A/B 评估（同窗口/同口径/带护栏）")
    ap.add_argument("--track", required=True, help="star | main")
    ap.add_argument("--models", required=True,
                    help="逗号分隔：路径 / models 下文件名 / registry model_version")
    ap.add_argument("--days", type=int, default=100, help="评估窗口决策日数（默认 100）")
    ap.add_argument("--end", default=None, help="窗口末端日期（默认数据末日）")
    ap.add_argument("--k", type=int, default=None, help="Top-K（默认取该轨配置）")
    ap.add_argument("--min-n", type=int, default=MIN_N, help="逐日截面最小样本数")
    ap.add_argument("--turnover", type=float, default=1.0,
                    help="每期换手比例（默认 1.0=全部换手，成本最保守）")
    ap.add_argument("--lookback", type=int, default=LOOKBACK_DAYS,
                    help="上下文 builder 回看自然日（默认 500，勿低于 400）")
    ap.add_argument("--train-end", default=None,
                    help="显式声明这批模型的训练截止日（YYYY-MM-DD）——"
                         "批量实验最可靠；覆盖 registry 与继承推断")
    ap.add_argument("--oos-from", default=None,
                    help="声明样本外起点；窗口起点早于它 → 护栏判不通过")
    ap.add_argument("--require-oos", action="store_true",
                    help="护栏不通过时以非零码退出（CI/上线前用）")
    ap.add_argument("--rebuild", action="store_true", help="强制重建面板")
    ap.add_argument("--json", default=None, help="把完整结果写入该 JSON 文件")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore
    from aiq.ml.eval_holdout import (check_missing_cols, check_oos,
                                    check_same_panel, compare_reports,
                                    pred_correlation)

    cfg = load_config()
    dd = Path(cfg["paths"]["data_dir"])
    store = SqliteStore(dd / cfg["paths"]["db_file"])
    models_dir = dd / "models"

    t_start = time.time()
    specs = [s.strip() for s in args.models.split(",") if s.strip()]
    if not specs:
        raise SystemExit("--models 为空")
    # 2026-10-27 修复（审计 A9 / task-12 D8）：允许单模型——部署的是"单个模型文件"，
    # 旧实现强制 ≥2 个（--models A,B）导致无法评估生产部署文件本身。
    # 单模型模式只输出指标 + 护栏，不做 A/B 判定（无对照组）。
    single_mode = len(specs) == 1
    if single_mode:
        print("ℹ 单模型模式：只输出指标与护栏，不做 A/B 判定")
    resolved = [resolve_model(s, models_dir, store, args.train_end) for s in specs]

    print("=" * 92)
    print("模型 A/B 评估器（scripts/eval_ab.py）")
    print("=" * 92)
    override_conflicts = []
    for r in resolved:
        src = r["train_end_source"]
        print(f"  模型 {r['version']:<34} train_end={r['train_end'] or '?'}"
              f"{'' if not src else ' (' + src + ')'}  {r['path'].name}")
        reg = r.get("train_end_registry")
        if args.train_end and reg and str(reg)[:10] > str(args.train_end)[:10]:
            override_conflicts.append((r["version"], reg, args.train_end))
    if override_conflicts:
        print("\n  ⚠ **--train-end 覆盖与 registry 冲突**（声明比实际更早 → 放宽护栏）：")
        for ver, reg, ov in override_conflicts:
            print(f"      {ver}: registry={reg}  声明={ov}")
        print("      本次结论**不得**作为上线证据；仅可用于调试流程。")

    panel = build_panel(cfg, store, args.track, args.days, end=args.end,
                        lookback_days=args.lookback, rebuild=args.rebuild,
                        verbose=not args.quiet)
    print(f"\n面板：{panel['panel_fp']['n_rows']:,} 行 / "
          f"{panel['panel_fp']['n_days']} 日 / {panel['panel_fp']['n_symbols']:,} 只  "
          f"窗口 {panel['eval_dates'][0]} ~ {panel['eval_dates'][-1]}  "
          f"（标签口径 {panel['target']}，h={panel.get('h')}，正例率 "
          f"{float(np.nanmean(panel['frame']['y_fit'])):.3f}）")

    reports = []
    for r in resolved:
        rep = evaluate_model(r["path"], r["version"], panel, min_n=args.min_n,
                             turnover=args.turnover, k=args.k)
        reports.append(rep)

    # ---- 护栏 ----
    # D12（审计 A11）：传入 label_h 做 h 日 purge——train_end 只早 1 天不算样本外
    oos = check_oos({rep["label"]: r["train_end"]
                     for rep, r in zip(reports, resolved)},
                    panel["eval_dates"][0], oos_from=args.oos_from,
                    label_h=int(panel.get("h") or 0) or None)
    panel_chk = check_same_panel([r["panel_fp"] for r in reports])
    corr = pred_correlation(
        reports[0].pop("_pred"), reports[1].pop("_pred"),
        panel["frame"]["date"].to_numpy(), k=reports[0]["k"],
        min_n=args.min_n) if len(reports) == 2 else None
    g = {"oos": oos, "panel": panel_chk, "reports": reports, "corr": corr}
    print_guardrails(g)
    print_table(reports, panel)

    # ---- 判定 ----
    verdicts = []
    print("\n" + "=" * 92)
    print("判定（主：净 Top-K alpha 逐日配对 t；辅：ICIR；前置：面板/缺列/等价）")
    print("=" * 92)
    if single_mode:
        print("  单模型：无对照组，跳过 A/B 判定（指标见上表；护栏见上）")
    elif len(reports) == 2:
        v = compare_reports(reports[0], reports[1],
                            name_a=reports[0]["label"], name_b=reports[1]["label"],
                            corr=corr, oos=oos, panel=panel_chk)
        verdicts.append(v)
        print(f"  verdict = {v['verdict']}   winner = {v['winner'] or '—'}")
        for rsn in v["reasons"]:
            print(f"    · {rsn}")
        if v["paired"]:
            print(f"    配对：n={v['paired']['n']}  "
                  f"Δalpha(净)={_f(v['paired']['diff_mean'], '%+.5f')}  "
                  f"SE={_f(v['paired']['se'], '%.5f')}  "
                  f"t={_f(v['paired']['t'], '%.2f')}")
    else:
        base = reports[0]
        for rep in reports[1:]:
            v = compare_reports(base, rep, name_a=base["label"],
                                name_b=rep["label"], oos=oos, panel=panel_chk)
            verdicts.append(v)
            print(f"  {base['label']} vs {rep['label']}: {v['verdict']}"
                  f"  winner={v['winner'] or '—'}  "
                  f"（t={_f((v['paired'] or {}).get('t'), '%.2f')}）")
    print()

    if args.json:
        out = {"window": [panel["eval_dates"][0], panel["eval_dates"][-1]],
               "track": args.track, "days": args.days, "k": reports[0]["k"],
               "panel_fp": panel["panel_fp"], "cost_rate": panel["cost_rate"],
               "turnover": args.turnover, "target": panel["target"],
               "guardrails": {"oos": oos, "panel": panel_chk,
                              "corr": corr},
               "reports": [{k: v for k, v in r.items() if not k.startswith("_")}
                           for r in reports],
               "verdicts": verdicts,
               "timings": panel.get("timings", {})}
        Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=2,
                                              default=str), encoding="utf-8")
        print(f"结果已写入 {args.json}")

    total = time.time() - t_start
    print(f"总耗时 {total:.1f}s（面板 "
          f"{panel.get('timings', {}).get('total', panel.get('timings', {}).get('cached', '?'))}s）")
    if args.require_oos and not oos["oos_ok"]:
        print("⚠ --require-oos：样本外检查未通过，退出码 3")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
