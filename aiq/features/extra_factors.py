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

SUPPORTED = ("float_ratio", "cap_log_rep", "days_since_list",
             "margin_bal_ratio", "margin_buy_ratio", "margin_net",
             "onin_div5", "flow_strength5", "follow_gap5", "vol_clv",
             "lev_main_div", "beta_shift", "twin_gap5",
             "looo_catchup", "looo_corr")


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
    if any(n in names for n in ("margin_bal_ratio", "margin_buy_ratio", "margin_net")):
        try:
            features = _add_margin(features, store, names)
        except Exception as e:  # noqa: BLE001
            logger.warning("两融因子计算失败（跳过）: %s", e)
    if "days_since_list" in names:
        try:
            features = _add_days_since_list(features, store)
        except Exception as e:  # noqa: BLE001
            logger.warning("days_since_list 计算失败（跳过该因子）: %s", e)
    if "cap_log_rep" in names:
        try:
            features = _add_cap_log_rep(features, cfg, store)
        except Exception as e:  # noqa: BLE001
            logger.warning("cap_log_rep 计算失败（跳过该因子）: %s", e)
    if "onin_div5" in names:
        try:
            features = _add_onin_div5(features, store)
        except Exception as e:  # noqa: BLE001
            logger.warning("onin_div5 计算失败（跳过该因子）: %s", e)
    if "flow_strength5" in names:
        try:
            features = _add_flow_strength5(features, store)
        except Exception as e:  # noqa: BLE001
            logger.warning("flow_strength5 计算失败（跳过该因子）: %s", e)
    if "vol_clv" in names:
        try:
            features = _add_vol_clv(features, store)
        except Exception as e:  # noqa: BLE001
            logger.warning("vol_clv 计算失败（跳过该因子）: %s", e)
    if "follow_gap5" in names:
        try:
            features = _add_follow_gap5(features, store)
        except Exception as e:  # noqa: BLE001
            logger.warning("follow_gap5 计算失败（跳过该因子）: %s", e)
    if "lev_main_div" in names:
        try:
            features = _add_levmain_div(features, store)
        except Exception as e:  # noqa: BLE001
            logger.warning("lev_main_div 计算失败（跳过该因子）: %s", e)
    if "beta_shift" in names:
        try:
            features = _add_beta_shift(features, store)
        except Exception as e:  # noqa: BLE001
            logger.warning("beta_shift 计算失败（跳过该因子）: %s", e)
    if "twin_gap5" in names:
        try:
            features = _add_twin_gap5(features, store)
        except Exception as e:  # noqa: BLE001
            logger.warning("twin_gap5 计算失败（跳过该因子）: %s", e)
    if any(n in names for n in ("looo_catchup", "looo_corr")):
        try:
            features = _add_looo_link(features, store, names)
        except Exception as e:  # noqa: BLE001
            logger.warning("looo 联动因子计算失败（跳过）: %s", e)
    return features


def _load_shares_anchors(store, cfg: dict) -> pd.DataFrame | None:
    """流通股本锚点表 `(symbol, d, shares)` 的**变化点**版本，带磁盘缓存。

    ## 为什么要缓存 + 压缩（2026-10-23 生产级性能事故）

    锚点 = `daily_valuation.market_cap / daily_bar.close`，需要在 550 万行估值 ×
    775 万行价格上做 join。实测：
      - 服务器（251GB）：join 6.9 秒，可接受；
      - **生产机（16GB）：直接把周期卡死**（dry-run 连续 6 分钟无输出、空闲内存
        只剩 3.3GB、CPU 空转 204 秒后仍在抖动）。

    两个根因，分别对应两处修复：
      ① **每次都重算** —— 用 `(daily_valuation 有市值的最大日期, 行数)` 做签名，
         命中即读盘（几十万行，毫秒级）；数据更新后签名变化会自动重算。
      ② **原始点太密** —— 流通股本是**分段常数**（两次增发/解禁之间每天都一样），
         因此只保留"首个锚点 + 相对上一个锚点变化 > 0.5%"的日期。as-of 语义
         完全不变（被丢掉的点取值与保留点相同），体积却从 550 万降到几十万。
    """
    from pathlib import Path as _Path

    _cache_f = None
    try:
        _dd = _Path(str((cfg.get("paths") or {}).get("data_dir") or ".")) / "cache"
        _sig_row = store.query_one(
            "SELECT MAX(trade_date) AS mx, COUNT(*) AS n FROM daily_valuation "
            "WHERE market_cap IS NOT NULL AND market_cap > 0 "
            "AND data_version = ?", (_cur_dv(),)) or {}
        _sig = f"{_sig_row.get('mx')}|{_sig_row.get('n')}"
        # ⚠️ 必须用**稳定哈希**：Python 的字符串 hash() 每个进程加盐随机化
        # （PYTHONHASHSEED），用它做文件名会导致**跨进程永不命中缓存** →
        # 每个周期都重算 550 万×775 万行的 join，16GB 生产机直接卡死
        # （2026-10-23 实测 dry-run 14 分钟无进展）。
        import hashlib as _hl
        _key = _hl.md5(_sig.encode("utf-8")).hexdigest()[:12]
        _cache_f = _dd / f"cap_anchor_{_key}.pkl"
        if _cache_f.exists():
            try:
                _a = pd.read_pickle(_cache_f)
                if isinstance(_a, pd.DataFrame) and not _a.empty:
                    logger.info("cap_log_rep: 命中股本锚点缓存 %s（%d 行）",
                                _cache_f.name, len(_a))
                    return _a
            except Exception:  # noqa: BLE001
                pass
    except Exception as e:  # noqa: BLE001
        logger.debug("股本锚点缓存不可用（将直算）: %s", e)
        _cache_f = None

    raw = pd.DataFrame(store.query(
        "SELECT v.symbol AS symbol, v.trade_date AS d, v.market_cap AS market_cap, "
        "       b.close AS close "
        "FROM daily_valuation v JOIN daily_bar b "
        "  ON b.symbol=v.symbol AND b.trade_date=v.trade_date AND b.data_version='v1' "
        "WHERE v.market_cap IS NOT NULL AND v.market_cap>0 AND b.close>0"))
    if raw.empty:
        return None
    raw["symbol"] = raw["symbol"].astype(str).str.zfill(6)
    _mc = pd.to_numeric(raw["market_cap"], errors="coerce")
    _cl = pd.to_numeric(raw["close"], errors="coerce").replace(0, np.nan)
    raw["shares"] = _mc / _cl
    raw["d"] = pd.to_datetime(raw["d"], errors="coerce")
    a = raw.dropna(subset=["d", "shares"])
    a = a[a["shares"] > 0][["symbol", "d", "shares"]]
    # 同一 (symbol, d) 可能多行 → 取中位，避免单点异常；必须按 d 全局有序
    a = a.groupby(["symbol", "d"], as_index=False)["shares"].median().sort_values("d")

    prev = a.groupby("symbol", sort=False)["shares"].shift(1)
    keep = prev.isna() | ((a["shares"] / prev - 1.0).abs() > 0.005)
    n0 = len(a)
    a = a[keep].reset_index(drop=True)
    logger.info("cap_log_rep: 股本锚点压缩 %d → %d 行（变化点）", n0, len(a))

    if _cache_f is not None:
        try:
            _cache_f.parent.mkdir(parents=True, exist_ok=True)
            a.to_pickle(_cache_f)
        except Exception as e:  # noqa: BLE001
            logger.debug("股本锚点缓存写入失败: %s", e)
    return a


def _add_cap_log_rep(features: pd.DataFrame, cfg: dict, store) -> pd.DataFrame:
    """`f_cap_log_rep`：**股本锚定重建**的 log 流通市值。

    ## 为什么需要它（2026-10-23 生产问题）

    `f_market_cap_log`（模型现有 107 列之一）取自 `daily_valuation.market_cap`，
    而该列来自**东财每日快照的 f21（流通市值）**——东财自 2026-08-07 被封，
    代码里早已有告警"每日快照路径断供，f_turnover/f_market_cap_log 将 NaN"。
    实测覆盖：9 月 48% → **10 月 0%（57,214 行全 NULL）**。即模型最近一个月
    的市值维度完全失效（LightGBM 走默认分支，等于丢掉 size 信息）。

    而 `turnover_rate` 10 月覆盖 99.8%（由 baostock 补过）——所以**只有市值这一列坏了**。

    ## 重建方式

        流通股本_i = market_cap_i / close_i        （历史锚点）
        流通股本(t) = 最近一个 ≤ t 的锚点           （as-of，只用已发生的数据）
        f_cap_log_rep(t) = log(流通股本(t) × close(t))

    股本只在增发/解禁时变化，用 as-of 前向取用是正确语义。
    锚点缺失的股票该列为 NaN（不臆造）。

    ## 性能（务必保持）

    锚点走 `_load_shares_anchors` 的磁盘缓存 + 变化点压缩；价格只取该批特征
    日期窗口内的行。**实盘（约 130 天）实测从"卡死"降到秒级**。
    """
    dts = pd.to_datetime(features["date"], errors="coerce")
    dmin, dmax = dts.min(), dts.max()
    if pd.isna(dmin) or pd.isna(dmax):
        return features

    anch = _load_shares_anchors(store, cfg)
    if anch is None or anch.empty:
        logger.warning("cap_log_rep: 无 market_cap×close 锚点，跳过")
        return features
    # as-of 只能用 ≤ 当日 的锚点（防未来）
    anch = anch[anch["d"] <= dmax]
    if anch.empty:
        logger.warning("cap_log_rep: 锚点日期全部晚于特征窗口，跳过")
        return features

    pmin = dmin.strftime("%Y-%m-%d")
    pmax = dmax.strftime("%Y-%m-%d")
    px = pd.DataFrame(store.query(
        "SELECT symbol, trade_date AS d, close FROM daily_bar WHERE data_version='v1' "
        "AND close>0 AND trade_date >= ? AND trade_date <= ?", (pmin, pmax)))
    if px.empty:
        return features
    px["symbol"] = px["symbol"].astype(str).str.zfill(6)
    px["close"] = pd.to_numeric(px["close"], errors="coerce")
    px["d"] = pd.to_datetime(px["d"], errors="coerce")
    px = px.dropna(subset=["d", "close"]).sort_values("d")

    m = pd.merge_asof(px, anch.sort_values("d"), on="d", by="symbol",
                      direction="backward")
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


def _cur_dv() -> str:
    """当前 data_version（延迟导入）。

    2026-10-25 教训：切 v2 后 daily_valuation/fundamental 有 v1+v2 两份同内容行，
    不带过滤的查询会让同一 (symbol, date) 重复 → merge_asof/pivot 语义错乱。
    """
    try:
        from aiq.ml import registry
        return registry.current_data_version()
    except Exception:  # noqa: BLE001
        return "v1"


def _add_float_ratio(features: pd.DataFrame, store) -> pd.DataFrame:
    """f_float_ratio = 流通市值 / 总市值（总市值按 report_date as-of 前向）。"""
    # 1) 总市值（报告期粒度；只保留正数）
    fc = pd.DataFrame(store.query(
        # 双版本共存必须过滤 data_version（v1/v2 各一份会让同 (symbol, report_date)
        # 重复，merge_asof 语义错乱）。2026-10-25 切 v2 实测。
        # 2026-10-26 修复（Codex 特征审计 四.4，**前视**）：旧实现用
        # report_date 作 as-of 键 —— 3/31 报告期、4/30 才公布的总市值，
        # 在 4/1 就参与计算（审计复现得 0.5）。改用真实披露日 announce_date。
        "SELECT symbol, COALESCE(announce_date, report_date) AS asof_date, "
        "report_date, total_cap FROM fundamental "
        "WHERE total_cap IS NOT NULL AND total_cap > 0 "
        "AND data_version = ?", (_cur_dv(),)))
    if fc.empty:
        logger.warning("float_ratio: fundamental.total_cap 全空，跳过")
        return features
    fc["symbol"] = fc["symbol"].astype(str).str.zfill(6)
    fc["d"] = pd.to_datetime(fc["asof_date"], errors="coerce")
    _n_fb = int(fc["d"].isna().sum())
    if _n_fb:
        fc.loc[fc["d"].isna(), "d"] = pd.to_datetime(
            fc.loc[fc["d"].isna(), "report_date"], errors="coerce")
        logger.warning("float_ratio: %d/%d 条缺 announce_date，回退 report_date"
                       "（存在前视风险）", _n_fb, len(fc))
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
        "WHERE market_cap IS NOT NULL AND market_cap > 0 "
        "AND data_version = ?", (_cur_dv(),)))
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

def _add_days_since_list(features: pd.DataFrame, store) -> pd.DataFrame:
    """`f_days_since_list`：距该股票**首个交易日**的天数（IPO/次新股年龄）。

    为什么值得试：A 股次新股的行为与老股显著不同（连板、解禁、次新炒作、
    估值体系差异），而现有 106 个特征里没有任何"上市年龄"维度。
    `instrument.list_date` 在表结构里但从未被填充（0/5,533）、也无代码使用，
    本因子用**已有数据免费推导**，不需要任何新抓取。

    口径：上市日 ≈ MIN(trade_date)（库内首个交易日），天数 = date − 上市日。

    ⚠️ 局限：库的日线起点约 2020-04，2020 年前上市的老股会被截断
    （天数上限约 2,300 天）。这不影响区分"次新股 vs 老股"（正是想要的信号），
    但对老股内部排序无意义。补到真实上市日后只改这一处即可。
    """
    if features is None or features.empty:
        return features
    first = pd.DataFrame(store.query(
        "SELECT symbol, MIN(trade_date) AS first_date FROM daily_bar "
        "WHERE data_version='v1' GROUP BY symbol"))
    if first.empty:
        return features
    first["symbol"] = first["symbol"].astype(str).str.zfill(6)
    first["first_date"] = pd.to_datetime(first["first_date"], errors="coerce")
    out = features.copy()
    out["_d"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.merge(first[["symbol", "first_date"]], on="symbol", how="left")
    out["f_days_since_list"] = (
        (out["_d"] - out["first_date"]).dt.days).astype("float32")
    out = out.drop(columns=["_d", "first_date"])
    v = out["f_days_since_list"]
    logger.info("days_since_list: 覆盖 %.1f%%  中位 %.0f 天",
                float(v.notna().mean()) * 100,
                float(v.median()) if v.notna().any() else -1)
    return out

_MARGIN_COLS = {
    "margin_bal_ratio": ("margin_bal", "market_cap"),
    "margin_buy_ratio": ("margin_buy", "amount"),
    "margin_net": ("margin_net", "market_cap"),
}


def _add_margin(features: pd.DataFrame, store, names: tuple[str, ...]) -> pd.DataFrame:
    """两融因子（杠杆维度，现有 104 个因子里完全没有）。

    ## 三个因子

        f_margin_bal_ratio = 融资余额 / 流通市值     杠杆拥挤度（越高越脆弱）
        f_margin_buy_ratio = 融资买入额 / 成交额     杠杆资金参与度
        f_margin_net       = (融资买入−偿还) / 流通市值  杠杆资金净流入

    ## 为什么在 SQL 里算

    `margin_daily` 五年约 400 万行，`daily_valuation.market_cap` 与
    `daily_bar.amount` 各自也是百万级。若全部读进 pandas 再 merge，内存与
    耗时都不划算；直接在 SQLite 里 JOIN 成"3 个浮点列 + 键"再 merge 到特征帧。

    ## 已知覆盖局限

    两融只覆盖**两融标的**（约 3,500~3,700 只，随年份变化；2021 年约 2,100 只）。
    非标的股票该因子为 NaN——树模型会把 NaN 单独分支，不会因此失效。
    数据起点是库内日线的 1,250 个交易日（约 2021-08），更早为 NaN。
    """
    if features is None or features.empty:
        return features
    lo = str(features["date"].min())[:10]
    hi = str(features["date"].max())[:10]
    want = {n: n in names for n in _MARGIN_COLS}
    if not any(want.values()):
        return features
    sql = f"""
        SELECT m.trade_date AS date, m.symbol,
               m.margin_bal / NULLIF(v.market_cap, 0)                    AS f_margin_bal_ratio,
               m.margin_buy / NULLIF(b.amount, 0)                        AS f_margin_buy_ratio,
               (m.margin_buy - COALESCE(m.margin_repay, 0))
                   / NULLIF(v.market_cap, 0)                             AS f_margin_net
          FROM margin_daily m
          -- 2026-10-26 修复（Codex 特征审计 四.3，**JOIN 扩行**）：旧 JOIN
          -- 未限制 data_version，双版本共存时一只股票一天变成 4 行、并得到
          -- 不同的比率。现在两个 JOIN 都锁定版本。
          JOIN daily_valuation v
            ON v.symbol = m.symbol AND v.trade_date = m.trade_date
           AND v.data_version = ?
          LEFT JOIN daily_bar b
            ON b.symbol = m.symbol AND b.trade_date = m.trade_date
           AND b.data_version = ?
         WHERE m.trade_date BETWEEN ? AND ?
    """
    try:
        _dv = _cur_dv()
        mg = pd.DataFrame(store.query(sql, (_dv, _dv, lo, hi)))
    except Exception as e:  # noqa: BLE001
        logger.warning("两融 JOIN 查询失败: %s", e)
        return features
    if mg.empty:
        logger.info("两融因子：区间 %s~%s 无数据（跳过）", lo, hi)
        return features
    # SQL 别名带 f_ 前缀（_MARGIN_COLS 的键不带）——这里统一成输出列名
    keep = ["date", "symbol"] + [f"f_{c}" for c, w in want.items() if w]
    mg = mg[[c for c in keep if c in mg.columns]]
    for c in keep[2:]:
        mg[c] = pd.to_numeric(mg[c], errors="coerce").astype("float32")
    out = features.merge(mg, on=["date", "symbol"], how="left")
    for c in keep[2:]:
        v = out[c]
        logger.info("两融因子 %s: 覆盖 %.1f%%  中位 %.4f", c,
                    float(v.notna().mean()) * 100,
                    float(v.median()) if v.notna().any() else float("nan"))
    return out


# ---------------------------------------------------------------------------
# 2026-10-29：新 alpha 候选（F 阶段第二轮 + 非标准因子），全部**后置**（不进程
# 特征缓存），用 ml.extra_factors 开关做单变量 A/B。来源：533d/171d 单因子筛选。
# ---------------------------------------------------------------------------


def _bars_open_close(store, lo: str, hi: str):
    """日线宽表 (close, open)，date × symbol；含 lo 前 45 天以支持 5 日滚动。"""
    start = (pd.Timestamp(lo) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    rows = store.query(
        "SELECT symbol, trade_date, open, close FROM daily_bar "
        "WHERE data_version = ? AND trade_date BETWEEN ? AND ?",
        (_cur_dv(), start, hi))
    b = pd.DataFrame(rows)
    if b.empty:
        return None
    b["trade_date"] = b["trade_date"].astype(str)
    b["symbol"] = b["symbol"].astype(str).str.zfill(6)
    close = b.pivot(index="trade_date", columns="symbol", values="close").astype("float64")
    openp = b.pivot(index="trade_date", columns="symbol", values="open").astype("float64")
    return close, openp


def _add_onin_div5(features: pd.DataFrame, store) -> pd.DataFrame:
    """f_onin_div5 = Σ5d 隔夜对数收益 − Σ5d 日内对数收益。

    实证（主板 2024-07~2026-09，533d；171d OOS）：
      533d IC −0.0437（HAC t −7.05），控制现役 102008 后增量 IC −0.0174（t −4.25）
      171d IC −0.0444（t −4.17），增量 −0.0169（t −2.83）
    方向：隔夜强/日内弱 → 未来收益高，故列值直接取 over−intra（正值预测上行）。
    与已有 f_intraday_5 的区别：新增了「隔夜」分量，两者并非线性重排。
    """
    if features is None or features.empty:
        return features
    lo = str(features["date"].min())[:10]
    hi = str(features["date"].max())[:10]
    w = _bars_open_close(store, lo, hi)
    if w is None:
        return features
    close, openp = w
    over = np.log(openp / close.shift(1).replace(0, np.nan))
    intra = np.log(close / openp.replace(0, np.nan))
    feat = (over.rolling(5, min_periods=3).sum()
            - intra.rolling(5, min_periods=3).sum()).stack()
    feat = feat.rename("f_onin_div5").reset_index()
    feat.columns = ["date", "symbol", "f_onin_div5"]
    feat["symbol"] = feat["symbol"].astype(str).str.zfill(6)
    out = features.merge(feat, on=["date", "symbol"], how="left")
    v = out["f_onin_div5"]
    logger.info("extra factor f_onin_div5: 覆盖 %.1f%%（%d 行）",
                float(v.notna().mean()) * 100, int(v.notna().sum()))
    return out


def _add_flow_strength5(features: pd.DataFrame, store) -> pd.DataFrame:
    """f_flow_strength5 = −(Σ5d 超大单净流入 / Σ5d 成交额)。

    实证：533d IC −0.0382（HAC t −6.18），控制现役后增量 −0.0119（t −2.72）；
          171d IC −0.0495（t −3.19），增量 −0.0190（t −1.84）。
    方向：主力净流入越强/越拥挤 → 未来越弱，故取负号让正值预测上行。
    注：① fund_flow_daily 无 data_version 列；② 其 amount 列大面积缺失，
        分母统一用 daily_bar.amount；③ 全 0 日（2024-07-16/2026-08-24 无数据）
        通过 min_periods 自然变 NaN，禁止 0 填充。
    """
    if features is None or features.empty:
        return features
    lo = str(features["date"].min())[:10]
    hi = str(features["date"].max())[:10]
    start = (pd.Timestamp(lo) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    rows = store.query(
        "SELECT f.trade_date AS trade_date, f.symbol AS symbol, "
        "       f.super_large_net AS sl, b.amount AS amt "
        "FROM fund_flow_daily f "
        "LEFT JOIN daily_bar b ON b.symbol = f.symbol "
        "  AND b.trade_date = f.trade_date AND b.data_version = ? "
        "WHERE f.trade_date BETWEEN ? AND ?", (_cur_dv(), start, hi))
    b = pd.DataFrame(rows)
    if b.empty:
        return features
    b["trade_date"] = b["trade_date"].astype(str)
    b["symbol"] = b["symbol"].astype(str).str.zfill(6)
    sl = b.pivot(index="trade_date", columns="symbol", values="sl").astype("float64")
    amt = b.pivot(index="trade_date", columns="symbol", values="amt").astype("float64")
    ratio = (sl.rolling(5, min_periods=3).sum()
             / amt.rolling(5, min_periods=3).sum().replace(0, np.nan))
    feat = (-ratio).stack().rename("f_flow_strength5").reset_index()
    feat.columns = ["date", "symbol", "f_flow_strength5"]
    feat["symbol"] = feat["symbol"].astype(str).str.zfill(6)
    out = features.merge(feat, on=["date", "symbol"], how="left")
    v = out["f_flow_strength5"]
    logger.info("extra factor f_flow_strength5: 覆盖 %.1f%%（%d 行）",
                float(v.notna().mean()) * 100, int(v.notna().sum()))
    return out


def _add_follow_gap5(features: pd.DataFrame, store) -> pd.DataFrame:
    """f_follow_gap5 = 行业内 z( 龙头(top-3 市值均值) 5 日收益 − 个股 5 日收益 )。

    实证：533d IC +0.0397（HAC t 4.39），控制现役后增量 +0.0226（t 3.05）；
          171d IC +0.0290（t 1.56），增量 +0.0071（t 0.55）。
    方向：跟随者跑输龙头（gap 正）→ 补涨空间 → 未来收益更高。
    龙头定义用行业内市值 top-3 均值（t4 预检：硬取 top-1 在 p10 行业噪声大）。
    行业均值/标准差在同一 (date, industry) 截面上算（as-of，无未来信息）。
    """
    if features is None or features.empty:
        return features
    lo = str(features["date"].min())[:10]
    hi = str(features["date"].max())[:10]
    start = (pd.Timestamp(lo) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    brow = store.query(
        "SELECT symbol, trade_date, close FROM daily_bar "
        "WHERE data_version = ? AND trade_date BETWEEN ? AND ?",
        (_cur_dv(), start, hi))
    b = pd.DataFrame(brow)
    if b.empty:
        return features
    b["trade_date"] = b["trade_date"].astype(str)
    b["symbol"] = b["symbol"].astype(str).str.zfill(6)
    close = b.pivot(index="trade_date", columns="symbol", values="close").astype("float64")
    r5 = (close / close.shift(5) - 1.0).stack().rename("r5").reset_index()
    r5.columns = ["date", "symbol", "r5"]
    vrow = store.query(
        "SELECT symbol, trade_date, market_cap FROM daily_valuation "
        "WHERE data_version = ? AND trade_date BETWEEN ? AND ?",
        (_cur_dv(), start, hi))
    v = pd.DataFrame(vrow)
    if v.empty:
        return features
    v["trade_date"] = v["trade_date"].astype(str)
    v["symbol"] = v["symbol"].astype(str).str.zfill(6)
    cap = v.pivot(index="trade_date", columns="symbol", values="market_cap").astype("float64")
    capl = cap.stack().rename("cap").reset_index()
    capl.columns = ["date", "symbol", "cap"]
    irow = store.query("SELECT symbol, industry FROM instrument")
    im = {str(r["symbol"]).zfill(6): (r.get("industry") or "未知")
          for r in irow} if irow else {}
    df = r5.merge(capl, on=["date", "symbol"], how="left")
    df["industry"] = df["symbol"].map(im)
    df = df.dropna(subset=["r5", "industry"])
    df["rk"] = df.groupby(["date", "industry"])["cap"].rank(
        method="first", ascending=False)
    lead = (df[df["rk"] <= 3].groupby(["date", "industry"])["r5"].mean()
            .rename("lead_r5").reset_index())
    df = df.merge(lead, on=["date", "industry"], how="left")
    df["gap"] = df["lead_r5"] - df["r5"]
    g = df.groupby(["date", "industry"])["gap"]
    df["f_follow_gap5"] = (df["gap"] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    out = features.merge(df[["date", "symbol", "f_follow_gap5"]],
                         on=["date", "symbol"], how="left")
    vv = out["f_follow_gap5"]
    logger.info("extra factor f_follow_gap5: 覆盖 %.1f%%（%d 行）",
                float(vv.notna().mean()) * 100, int(vv.notna().sum()))
    return out


def _add_vol_clv(features: pd.DataFrame, store) -> pd.DataFrame:
    """f_vol_clv = −( 20 日成交额 z 分数 × 当日收盘位置 CLV )。

    GPT 提案 ASA（异常卖压吸收）的实证拆解产物：ASA 的乘法形式（S·V·CLV）在
    533d/171d 均无增量（增量 t 0.16/2.20 且方向不稳），但其中「**放量 × 收盘
    位置**」这一交互单独最强：
      533d IC −0.0148（HAC t −7.26），控制现役 102008 后增量 −0.0115（t −6.66）
      171d IC −0.0120（t −2.79），增量 −0.0060（t −1.82）
    方向：放量且收在高位 → 未来走弱，故取负号（正值预测上行）。
    CLV = (2C−H−L)/(H−L+eps) ∈ [−1,1]；V = zscore20(log1p(amount))。
    """
    if features is None or features.empty:
        return features
    lo = str(features["date"].min())[:10]
    hi = str(features["date"].max())[:10]
    start = (pd.Timestamp(lo) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    rows = store.query(
        "SELECT symbol, trade_date, high, low, close, amount FROM daily_bar "
        "WHERE data_version = ? AND trade_date BETWEEN ? AND ?",
        (_cur_dv(), start, hi))
    b = pd.DataFrame(rows)
    if b.empty:
        return features
    b["trade_date"] = b["trade_date"].astype(str)
    b["symbol"] = b["symbol"].astype(str).str.zfill(6)
    for c in ("high", "low", "close", "amount"):
        b[c] = pd.to_numeric(b[c], errors="coerce")
    piv = {c: b.pivot(index="trade_date", columns="symbol", values=c).astype("float64")
           for c in ("high", "low", "close", "amount")}
    hl = (piv["high"] - piv["low"]).replace(0, np.nan)
    clv = (2 * piv["close"] - piv["high"] - piv["low"]) / hl
    logamt = np.log1p(piv["amount"])
    vz = ((logamt - logamt.rolling(20, min_periods=10).mean())
          / logamt.rolling(20, min_periods=10).std().replace(0, np.nan))
    feat = (-(vz * clv)).stack().rename("f_vol_clv").reset_index()
    feat.columns = ["date", "symbol", "f_vol_clv"]
    feat["symbol"] = feat["symbol"].astype(str).str.zfill(6)
    out = features.merge(feat, on=["date", "symbol"], how="left")
    v = out["f_vol_clv"]
    logger.info("extra factor f_vol_clv: 覆盖 %.1f%%（%d 行）",
                float(v.notna().mean()) * 100, int(v.notna().sum()))
    return out


def _add_levmain_div(features: pd.DataFrame, store) -> pd.DataFrame:
    """f_lev_main_div = 截面秩(两融买入强度) − 截面秩(主力超大单净流入强度)。

    机制（2026-10-29 新假设，经单因子筛选验证）：
      · inst5 = Σ5d(super_large_net) / Σ5d(amount)（主力资金强度）；
      · lev5  = Σ5d(margin_buy) / Σ5d(amount)（杠杆资金参与度）；
      · 两者同源于"资金"，但主体不同：主力（机构/大单）vs 杠杆散户。
        哪个占优，未来 20 日收益方向相反——实证（控制 102008 后增量 IC）：
          533d −0.0284（HAC t −8.05）、171d −0.0337（t −5.88），双窗一致。
    符号：原始定义（inst − lev）为负向预测 → 输出取 **lev_rank − inst_rank**，
      使"值越大 → 未来越强"与其它特征一致。
    覆盖：仅两融标的（~60%），非两融为 NaN（树模型自行分支）。
    """
    if features is None or features.empty:
        return features
    lo = str(features["date"].min())[:10]
    hi = str(features["date"].max())[:10]
    start = (pd.Timestamp(lo) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    rows = store.query(
        "SELECT m.trade_date AS date, m.symbol AS symbol, "
        "       m.margin_buy AS lev_buy, f.super_large_net AS sl, "
        "       b.amount AS amt "
        "FROM margin_daily m "
        "LEFT JOIN fund_flow_daily f ON f.symbol = m.symbol "
        "  AND f.trade_date = m.trade_date "
        "LEFT JOIN daily_bar b ON b.symbol = m.symbol "
        "  AND b.trade_date = m.trade_date AND b.data_version = ? "
        "WHERE m.trade_date BETWEEN ? AND ?", (_cur_dv(), start, hi))
    df = pd.DataFrame(rows)
    if df.empty:
        return features
    df["date"] = df["date"].astype(str)
    df["symbol"] = df["symbol"].astype(str).str.zfill(6)
    for c in ("lev_buy", "sl", "amt"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    lev = df.pivot(index="date", columns="symbol", values="lev_buy").astype("float64")
    sl = df.pivot(index="date", columns="symbol", values="sl").astype("float64")
    amt = df.pivot(index="date", columns="symbol", values="amt").astype("float64")
    a5 = amt.rolling(5, min_periods=3).sum().replace(0, np.nan)
    inst5 = sl.rolling(5, min_periods=3).sum() / a5
    lev5 = lev.rolling(5, min_periods=3).sum() / a5
    # 逐日截面秩（pct）后再相减
    factor = lev5.rank(pct=True, axis=1) - inst5.rank(pct=True, axis=1)
    feat = factor.stack().rename("f_lev_main_div").reset_index()
    feat.columns = ["date", "symbol", "f_lev_main_div"]
    feat["symbol"] = feat["symbol"].astype(str).str.zfill(6)
    out = features.merge(feat, on=["date", "symbol"], how="left")
    v = out["f_lev_main_div"]
    logger.info("extra factor f_lev_main_div: 覆盖 %.1f%%（%d 行）",
                float(v.notna().mean()) * 100, int(v.notna().sum()))
    return out


def _add_beta_shift(features: pd.DataFrame, store) -> pd.DataFrame:
    """f_beta_shift = 60 日滚动市场 beta 的 20 日变化（Δbeta）。

    机制（2026-10-29 截面联动类新假设）：
      β 上升 = 个股对市场风险的暴露在提升（常伴随资金/风格轮动、风险偏好切换），
      横截面上 β 正在上升的股票，未来 20 日行业中性收益更高。
    实证（控制 102008 后增量 IC）：
      533d +0.0260（HAC t +5.30）、171d +0.0216（t +2.47），双窗同向。
    β 用 60 日窗口、与沪深300日收益的协方差/方差计算；只用 t 及以前数据。
    """
    if features is None or features.empty:
        return features
    lo = str(features["date"].min())[:10]
    hi = str(features["date"].max())[:10]
    start = (pd.Timestamp(lo) - pd.Timedelta(days=110)).strftime("%Y-%m-%d")
    rows = store.query(
        "SELECT symbol, trade_date, close FROM daily_bar "
        "WHERE data_version = ? AND trade_date BETWEEN ? AND ?",
        (_cur_dv(), start, hi))
    b = pd.DataFrame(rows)
    if b.empty:
        return features
    b["trade_date"] = b["trade_date"].astype(str)
    b["symbol"] = b["symbol"].astype(str).str.zfill(6)
    idx = b[b["symbol"] == "000300"].set_index("trade_date")["close"].astype("float64")
    if idx.empty:
        return features
    idx = idx.sort_index()
    idx_ret = idx.pct_change()
    b = b[b["symbol"] != "000300"]
    close = b.pivot(index="trade_date", columns="symbol", values="close").astype("float64")
    ret = close.pct_change(fill_method=None)
    ir = idx_ret.reindex(ret.index)
    rmean = ret.rolling(60, min_periods=30).mean()
    imean = ir.rolling(60, min_periods=30).mean()
    covar = (ret.mul(ir, axis=0)).rolling(60, min_periods=30).mean() - rmean.mul(imean, axis=0)
    ivar = (ir ** 2).rolling(60, min_periods=30).mean() - imean ** 2
    beta = covar.div(ivar.replace(0, np.nan), axis=0)
    feat = (beta - beta.shift(20)).stack().rename("f_beta_shift").reset_index()
    feat.columns = ["date", "symbol", "f_beta_shift"]
    feat["symbol"] = feat["symbol"].astype(str).str.zfill(6)
    out = features.merge(feat, on=["date", "symbol"], how="left")
    v = out["f_beta_shift"]
    logger.info("extra factor f_beta_shift: 覆盖 %.1f%%（%d 行）",
                float(v.notna().mean()) * 100, int(v.notna().sum()))
    return out


def _add_twin_gap5(features: pd.DataFrame, store) -> pd.DataFrame:
    """f_twin_gap5 = 行业内 top-3 高相关伙伴的 5 日收益均值 − 个股自身 5 日收益。

    机制（2026-10-29 个股间联动假设）：
      每只股票在行业内找过去 60 日相关性最高的 3 只伙伴（剔除自身），
      若伙伴们最近 5 日明显上涨而自己没跟上 → 未来 20 日补涨。
    实证（控制 102008 后增量 IC）：
      533d +0.0249（HAC t +4.09）、171d +0.0137（t +1.24），方向一致。
    实现：行业内 60 日滚动相关矩阵（滑动窗口 + einsum），每天取 top3；
      仅行业成员数 >=4 的股票可得值，其余 NaN。
    """
    if features is None or features.empty:
        return features
    lo = str(features["date"].min())[:10]
    hi = str(features["date"].max())[:10]
    start = (pd.Timestamp(lo) - pd.Timedelta(days=110)).strftime("%Y-%m-%d")
    rows = store.query(
        "SELECT symbol, trade_date, close FROM daily_bar "
        "WHERE data_version = ? AND trade_date BETWEEN ? AND ?",
        (_cur_dv(), start, hi))
    b = pd.DataFrame(rows)
    if b.empty:
        return features
    b["trade_date"] = b["trade_date"].astype(str)
    b["symbol"] = b["symbol"].astype(str).str.zfill(6)
    close = b.pivot(index="trade_date", columns="symbol", values="close").astype("float64")
    ret = close.pct_change(fill_method=None)
    ir = store.query("SELECT symbol, industry FROM instrument")
    ind_map = {str(r["symbol"]).zfill(6): (r.get("industry") or "未知") for r in ir} if ir else {}
    ind_of = pd.Series({c: ind_map.get(c, "未知") for c in close.columns})
    T = len(ret.index)
    W = 60
    out = np.full((T, len(close.columns)), np.nan)
    ret5 = ret.rolling(5, min_periods=3).sum().values
    cols_all = list(close.columns)
    ri = {c: k for k, c in enumerate(cols_all)}
    for ind, grp in ind_of.groupby(ind_of):
        cols = list(grp.index)
        n = len(cols)
        if n < 4:
            continue
        idxs = [ri[c] for c in cols]
        X = ret[cols].values
        if T <= W + 6:
            continue
        sw = np.lib.stride_tricks.sliding_window_view(X, W, axis=0)
        sw = np.transpose(sw, (0, 2, 1))
        Xc = sw - sw.mean(axis=1, keepdims=True)
        cov = np.einsum("twi,twj->tij", Xc, Xc) / W
        var = np.einsum("tii->ti", cov)
        sd = np.sqrt(np.maximum(var, 1e-12))
        corr = cov / (sd[:, :, None] * sd[:, None, :])
        d = np.arange(n)
        corr[:, d, d] = -np.inf
        order = np.argsort(-corr, axis=2)[:, :, :3]
        for t in range(corr.shape[0]):
            day = t + W - 1
            if day >= T:
                break
            o = order[t]
            for ii in range(n):
                js = o[ii]
                peer = float(np.nanmean(ret5[day, [idxs[j] for j in js]]))
                own = ret5[day, idxs[ii]]
                if np.isfinite(peer) and np.isfinite(own):
                    out[day, idxs[ii]] = peer - own
        del sw, Xc, cov, corr, order
    feat = pd.DataFrame(out, index=ret.index, columns=cols_all).stack().rename("f_twin_gap5").reset_index()
    feat.columns = ["date", "symbol", "f_twin_gap5"]
    feat["symbol"] = feat["symbol"].astype(str).str.zfill(6)
    res = features.merge(feat, on=["date", "symbol"], how="left")
    v = res["f_twin_gap5"]
    logger.info("extra factor f_twin_gap5: 覆盖 %.1f%%（%d 行）",
                float(v.notna().mean()) * 100, int(v.notna().sum()))
    return res


def _add_looo_link(features: pd.DataFrame, store, names: tuple[str, ...]) -> pd.DataFrame:
    """行业内 leave-one-out 联动因子：
      f_looo_catchup = corr60(个股, 行业剔除自身) × 行业(剔除自身)5日收益 − 个股5日收益
      f_looo_corr    = corr60(个股, 行业剔除自身)（联动强度）
    实证（控制 102008 后增量 IC）：
      looo_catchup 533d +0.0227(t 3.27) / 171d +0.0063(t 0.57)
      looo_corr    533d +0.0241(t 2.96) / 171d +0.0265(t 1.29)
    """
    if features is None or features.empty:
        return features
    want = [n for n in ("looo_catchup", "looo_corr") if n in names]
    if not want:
        return features
    lo = str(features["date"].min())[:10]
    hi = str(features["date"].max())[:10]
    start = (pd.Timestamp(lo) - pd.Timedelta(days=110)).strftime("%Y-%m-%d")
    rows = store.query(
        "SELECT symbol, trade_date, close FROM daily_bar "
        "WHERE data_version = ? AND trade_date BETWEEN ? AND ?",
        (_cur_dv(), start, hi))
    b = pd.DataFrame(rows)
    if b.empty:
        return features
    b["trade_date"] = b["trade_date"].astype(str)
    b["symbol"] = b["symbol"].astype(str).str.zfill(6)
    close = b.pivot(index="trade_date", columns="symbol", values="close").astype("float64")
    ret = close.pct_change(fill_method=None)
    ir = store.query("SELECT symbol, industry FROM instrument")
    ind_map = {str(r["symbol"]).zfill(6): (r.get("industry") or "未知") for r in ir} if ir else {}
    ind_of = pd.Series({c: ind_map.get(c, "未知") for c in close.columns})
    T = len(ret.index)
    W = 60
    cap = np.full((T, len(close.columns)), np.nan)
    cor = np.full((T, len(close.columns)), np.nan)
    cols_all = list(close.columns)
    ri = {c: k for k, c in enumerate(cols_all)}
    for ind, grp in ind_of.groupby(ind_of):
        cols = list(grp.index)
        n = len(cols)
        if n < 3:
            continue
        idxs = [ri[c] for c in cols]
        X = ret[cols]
        ind_sum = X.sum(axis=1)
        Y = pd.DataFrame({c: (ind_sum - X[c]) / (n - 1) for c in cols}, index=X.index)
        mx = X.rolling(W, min_periods=30).mean(); my = Y.rolling(W, min_periods=30).mean()
        mxy = (X * Y).rolling(W, min_periods=30).mean()
        vx = (X ** 2).rolling(W, min_periods=30).mean() - mx ** 2
        vy = (Y ** 2).rolling(W, min_periods=30).mean() - my ** 2
        c60 = (mxy - mx * my) / np.sqrt(vx * vy)
        own5 = X.rolling(5, min_periods=3).sum()
        peer5 = (ind_sum.rolling(5, min_periods=3).sum().values[:, None] - own5.values) / (n - 1)
        gap = c60.values * peer5 - own5.values
        for kk, c in enumerate(cols):
            cor[:, idxs[kk]] = c60[c].values
            cap[:, idxs[kk]] = gap[:, kk]
    parts = []
    if "looo_catchup" in want:
        parts.append(pd.DataFrame(cap, index=ret.index, columns=cols_all).stack().rename("f_looo_catchup"))
    if "looo_corr" in want:
        parts.append(pd.DataFrame(cor, index=ret.index, columns=cols_all).stack().rename("f_looo_corr"))
    feat = pd.concat(parts, axis=1).reset_index()
    feat.columns = ["date", "symbol"] + [c for c in feat.columns[2:]]
    feat["symbol"] = feat["symbol"].astype(str).str.zfill(6)
    res = features.merge(feat, on=["date", "symbol"], how="left")
    for c in [c for c in res.columns if c.startswith("f_looo_")]:
        logger.info("extra factor %s: 覆盖 %.1f%%", c, float(res[c].notna().mean()) * 100)
    return res
