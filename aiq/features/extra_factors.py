# -*- coding: utf-8 -*-
"""缓存后置的额外因子（2026-10-23）。

## 为什么单独成模块、而不是写进 features/pipeline.py

`feature_cache_path()` 的缓存键 = `data_version | pipeline.py 等源文件的 mtime`。
因此**任何**对 `pipeline.py` 的编辑都会让已建好的特征缓存（服务器上要建 1 小时）
立刻作废。把新因子放在缓存**之后**的独立模块里，就能：

- 不改缓存指纹 → 已建的缓存继续有效；
- 逐个因子用 `ml.extra_factors` 开关控制 → 可以在同一份缓存上做 A/B；
- 默认空列表 → 零成本、行为逐字节不变。

## 已实现的因子

### `float_ratio` —— 流通比例（A 股特有的"解禁压力"代理）

    float_ratio = 流通市值 / 总市值 = daily_valuation.market_cap / fundamental.total_cap

沪深实测该比例在 **0.736~0.997** 之间变化（同一报告期内跨股票），
即"限售股占比"从 0.3% 到 26.4%。流通比例越低 → 未来解禁抛压越大（A 股实证负向，
且与现有 107 列里的任何一列都不共线：现有只有 `f_market_cap_log`（流通市值绝对水平），
没有任何"结构"维度）。

- 总市值按 `report_date` **as-of 前向取用**（只用当日已公布的报告期，无未来函数）；
- 分母缺失/≤0 → NaN（下游按覆盖率门槛自然剔除，不臆造数据）。

## 用法

    # config.yaml
    ml:
      extra_factors: ["float_ratio"]

调用（train.py 在特征帧加载后、切分样本前）：
    features = add_extra_factors(features, cfg, store)
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SUPPORTED = ("float_ratio", "cap_log_rep")


def _wanted(cfg: dict) -> list[str]:
    """读 ml.extra_factors，过滤不支持的名字（未知名字只告警，不中断训练）。"""
    raw = (cfg.get("ml") or {}).get("extra_factors") or []
    if isinstance(raw, str):
        raw = [raw]
    out, unknown = [], []
    for name in raw:
        n = str(name).strip()
        if not n:
            continue
        if n in SUPPORTED:
            out.append(n)
        else:
            unknown.append(n)
    if unknown:
        logger.warning("ml.extra_factors 含未知因子（忽略）: %s；支持: %s",
                       ",".join(unknown), ",".join(SUPPORTED))
    return out


def add_extra_factors(features: pd.DataFrame, cfg: dict, store) -> pd.DataFrame:
    """在特征帧上原地追加额外因子列。未配置时**原样返回**（零成本）。"""
    names = _wanted(cfg)
    if not names or features is None or features.empty:
        return features

    if "float_ratio" in names:
        try:
            features = _add_float_ratio(features, store)
        except Exception as e:  # noqa: BLE001
            logger.warning("float_ratio 计算失败（跳过该因子）: %s", e)
    if "cap_log_rep" in names:
        try:
            features = _add_cap_log_rep(features, store)
        except Exception as e:  # noqa: BLE001
            logger.warning("cap_log_rep 计算失败（跳过该因子）: %s", e)
    return features


def _add_cap_log_rep(features: pd.DataFrame, store) -> pd.DataFrame:
    """`f_cap_log_rep`：**股本锚定重建**的 log 流通市值。

    ## 为什么需要它（2026-10-23 生产问题）

    `f_market_cap_log`（模型现有 107 列之一）取自 `daily_valuation.market_cap`，
    而该列来自**东财每日快照的 f21（流通市值）**——东财自 2026-08-07 被封，
    代码里早已有告警"每日快照路径断供，f_turnover/f_market_cap_log 将 NaN"。
    实测覆盖：9 月 48% → **10 月 0%（57,214 行全 NULL）**。即模型最近一个月
    的市值维度完全失效（LightGBM 走默认分支，等于丢掉 size 信息）。

    而 `turnover_rate` 10 月覆盖 99.8%（由 baostock 补过）——所以**只有市值这一列坏了**。

    ## 重建方式

        流通股本_i = market_cap_i / close_i        （历史锚点，5,569 只股票有）
        流通股本(t) = 最近一个 ≤ t 的锚点           （as-of，只用已发生的数据）
        f_cap_log_rep(t) = log(流通股本(t) × close(t))

    股本只在增发/解禁时变化，用 as-of 前向取用是正确语义（不是"fillna 糊过去"）。
    锚点缺失的股票该列为 NaN（不臆造）。
    """
    # 1) 锚点：market_cap 与 close 同时存在的行 → 流通股本
    anch = pd.DataFrame(store.query(
        "SELECT v.symbol AS symbol, v.trade_date AS d, v.market_cap AS market_cap, "
        "       b.close AS close "
        "FROM daily_valuation v JOIN daily_bar b "
        "  ON b.symbol=v.symbol AND b.trade_date=v.trade_date AND b.data_version='v1' "
        "WHERE v.market_cap IS NOT NULL AND v.market_cap>0 AND b.close>0"))
    if anch.empty:
        logger.warning("cap_log_rep: 无 market_cap×close 锚点，跳过")
        return features
    anch["symbol"] = anch["symbol"].astype(str).str.zfill(6)
    anch["market_cap"] = pd.to_numeric(anch["market_cap"], errors="coerce")
    anch["close"] = pd.to_numeric(anch["close"], errors="coerce")
    anch["shares"] = anch["market_cap"] / anch["close"]
    anch["d"] = pd.to_datetime(anch["d"], errors="coerce")
    anch = anch.dropna(subset=["d", "shares"])
    anch = anch[anch["shares"] > 0][["symbol", "d", "shares"]].sort_values("d")
    # 同一 (symbol, d) 可能多行 → 取中位，避免单点异常。
    # ⚠️ groupby 之后顺序变成 [symbol, d]，必须**重新按 d 排序**：merge_asof 要求
    #    right 帧按 on 键全局有序（否则 "right keys must be sorted"）。
    anch = anch.groupby(["symbol", "d"], as_index=False)["shares"].median() \
               .sort_values("d")

    # 2) 目标 (symbol, date) 的收盘价
    px = pd.DataFrame(store.query(
        "SELECT symbol, trade_date AS d, close FROM daily_bar WHERE data_version='v1' "
        "AND close>0"))
    px["symbol"] = px["symbol"].astype(str).str.zfill(6)
    px["close"] = pd.to_numeric(px["close"], errors="coerce")
    px["d"] = pd.to_datetime(px["d"], errors="coerce")
    px = px.dropna(subset=["d", "close"]).sort_values("d")

    # 3) as-of 取最近股本，再 × 当日收盘
    m = pd.merge_asof(px, anch, on="d", by="symbol", direction="backward")
    with np.errstate(divide="ignore", invalid="ignore"):
        cap = m["shares"] * m["close"]
    cap = cap.where(np.isfinite(cap) & (cap > 0))
    m["f_cap_log_rep"] = np.log(cap).astype("float32")

    n_ok = int(m["f_cap_log_rep"].notna().sum())
    logger.info("cap_log_rep: %d/%d 行有值（%.1f%%），log 市值 p10/50/90 = "
                "%.2f/%.2f/%.2f", n_ok, len(m), n_ok / max(len(m), 1) * 100,
                *(m["f_cap_log_rep"].quantile([0.1, 0.5, 0.9])
                  .fillna(np.nan).to_numpy()))

    key = m[["symbol", "d", "f_cap_log_rep"]].copy()
    if not pd.api.types.is_datetime64_any_dtype(features["date"]):
        key["date"] = key["d"].dt.strftime("%Y-%m-%d")
    else:
        key["date"] = key["d"]
    return features.merge(key[["symbol", "date", "f_cap_log_rep"]],
                          on=["symbol", "date"], how="left")


def _add_float_ratio(features: pd.DataFrame, store) -> pd.DataFrame:
    """f_float_ratio = 流通市值 / 总市值（总市值按 report_date as-of 前向）。"""
    # 1) 总市值（报告期粒度；只保留正数）
    fc = pd.DataFrame(store.query(
        "SELECT symbol, report_date, total_cap FROM fundamental "
        "WHERE total_cap IS NOT NULL AND total_cap > 0"))
    if fc.empty:
        logger.warning("float_ratio: fundamental.total_cap 全空，跳过")
        return features
    fc["symbol"] = fc["symbol"].astype(str).str.zfill(6)
    fc["d"] = pd.to_datetime(fc["report_date"], errors="coerce")
    fc = fc.dropna(subset=["d"]).sort_values(["symbol", "d"])
    fc["total_cap"] = pd.to_numeric(fc["total_cap"], errors="coerce")
    fc = fc[fc["total_cap"] > 0][["symbol", "d", "total_cap"]]
    # ⚠️ merge_asof 要求 left/right 都按 **on 键**（这里是 d）全局排序；
    #    按 ["symbol","d"] 排序会抛 "left keys must be sorted"。
    #    全局按 d 排序后，每个 by-group 内的 d 自然也是升序，满足要求。
    fc = fc.sort_values("d")

    # 2) 流通市值（日频）
    mv = pd.DataFrame(store.query(
        "SELECT symbol, trade_date, market_cap FROM daily_valuation "
        "WHERE market_cap IS NOT NULL AND market_cap > 0"))
    mv["symbol"] = mv["symbol"].astype(str).str.zfill(6)
    mv["d"] = pd.to_datetime(mv["trade_date"], errors="coerce")
    mv["market_cap"] = pd.to_numeric(mv["market_cap"], errors="coerce")
    mv = mv.dropna(subset=["d"])
    mv = mv[["symbol", "d", "market_cap"]]
    if mv.empty:
        logger.warning("float_ratio: daily_valuation.market_cap 全空，跳过")
        return features

    # 3) 对特征帧的 (symbol, date) 取 as-of：总市值 = 最近一个 report_date <= date
    key = features[["symbol", "date"]].drop_duplicates().copy()
    key["symbol"] = key["symbol"].astype(str).str.zfill(6)
    key["d"] = pd.to_datetime(key["date"], errors="coerce")
    key = key.dropna(subset=["d"]).sort_values("d")
    if key.empty:
        return features

    merged = pd.merge_asof(key, fc, on="d", by="symbol", direction="backward")
    merged = pd.merge(merged, mv, on=["symbol", "d"], how="left")

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = merged["market_cap"] / merged["total_cap"]
    # 结构校验：流通市值不应显著大于总市值（>1.5 视为口径/单位异常 → NaN）
    bad = (ratio > 1.5) | (ratio <= 0)
    n_bad = int(bad.sum())
    ratio = ratio.where(~bad)
    merged["f_float_ratio"] = ratio.astype("float32")

    n_ok = int(merged["f_float_ratio"].notna().sum())
    logger.info("float_ratio: %d/%d 个 (symbol,date) 有值（%.1f%%），"
                "越界剔除 %d 行；分布 p10/50/90 = %.3f/%.3f/%.3f",
                n_ok, len(merged), n_ok / max(len(merged), 1) * 100, n_bad,
                *(merged["f_float_ratio"].quantile([0.1, 0.5, 0.9]).fillna(np.nan)
                  .to_numpy()))

    out_key = merged[["symbol", "d", "f_float_ratio"]].copy()
    # 回接时的日期 dtype 必须与特征帧一致：特征帧的 date 通常是字符串
    # （parquet/pickle 存成 'YYYY-MM-DD'），而这里因为 merge_asof 被转成了
    # datetime64。不统一会 merge 出全 NaN（静默失效）。
    if not pd.api.types.is_datetime64_any_dtype(features["date"]):
        out_key["date"] = out_key["d"].dt.strftime("%Y-%m-%d")
    else:
        out_key["date"] = out_key["d"]
    out = features.merge(out_key[["symbol", "date", "f_float_ratio"]],
                         on=["symbol", "date"], how="left")
    return out
