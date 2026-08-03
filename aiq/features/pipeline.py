"""特征管线 —— 全项目唯一特征计算入口。

回测（逐决策日 T，asof=T 收盘）与实盘（asof=now）共用同一实现；
离线特征表用 compute_features_bulk（同样基于 technical.features_bulk），
与逐点计算完全一致（防实现偏斜 + 防未来函数）。
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Sequence

import numpy as np
import pandas as pd

from aiq.data.point_in_time import PointInTimeView
from aiq.features import fundamental as _fund
from aiq.features import technical as _tech

logger = logging.getLogger(__name__)

FEATURE_PREFIX = "f_"

# 行业内截面中性化候选特征（P1-7）：基本面 + 动量/估值关键项
_INDUSTRY_NEUTRAL_COLS = ["f_pe", "f_pb", "f_roe", "f_net_profit_yoy",
                          "f_ret_20", "f_ret_60"]


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(FEATURE_PREFIX) and c != "f_date"]


def _load_sentiment_by_date(store) -> dict[str, dict[str, dict]]:
    """从库读取情绪快照 → {date: {symbol: {f_xxx: value}}}。

    仅当日快照有数据（历史被东财封锁），故情绪特征只在快照日可用；
    未抓取到的日期返回空 dict（对应特征列保持 NaN，模型不依赖）。
    """
    try:
        ff = store.query("SELECT trade_date, symbol, main_net, super_large_net, large_net, "
                         "turnover_rate, amount FROM fund_flow_daily")
        zt = store.query("SELECT trade_date, symbol, change_pct, first_limit_time, "
                         "last_limit_time, open_times, limit_stat FROM limit_up_pool")
        lhb = store.query("SELECT trade_date, symbol, net_buy, buy_amt, sell_amt FROM lhb_record")
    except Exception as e:  # noqa: BLE001
        logger.warning("情绪快照读取失败: %s", e)
        return {}

    out: dict[str, dict[str, dict]] = {}
    for row in ff:
        d = row["trade_date"]
        out.setdefault(d, {}).setdefault(row["symbol"], {})["f_main_net"] = row["main_net"]
        out[d][row["symbol"]]["f_super_large_net"] = row["super_large_net"]
        out[d][row["symbol"]]["f_large_net"] = row["large_net"]
    for row in zt:
        d = row["trade_date"]
        sym_row = out.setdefault(d, {}).setdefault(row["symbol"], {})
        sym_row["f_is_zt"] = 1.0
        sym_row["f_zt_open_times"] = row["open_times"]
        if row["limit_stat"]:
            try:
                sym_row["f_zt_cont"] = float(str(row["limit_stat"]).split("/")[0])
            except (ValueError, IndexError):
                pass
    for row in lhb:
        d = row["trade_date"]
        sym_row = out.setdefault(d, {}).setdefault(row["symbol"], {})
        sym_row["f_lhb_net"] = row["net_buy"]
        sym_row["f_lhb_buy"] = row["buy_amt"]
    return out


def _add_sentiment(df: pd.DataFrame, sentiment_by_date: dict[str, dict[str, dict]]) -> pd.DataFrame:
    """为特征表附加情绪列（as-of：按特征行 date 对齐当日快照）。

    sentiment_by_date 为空（历史段无快照）时静默返回，不产生列——
    保证历史训练特征与实盘当日特征行为一致（列缺失时不报错）。
    """
    if not sentiment_by_date:
        return df
    out = df.copy()
    dates = out["date"].astype(str)
    syms = out["symbol"].astype(str)
    for i in range(len(out)):
        d, s = dates.iloc[i], syms.iloc[i]
        rec = sentiment_by_date.get(d, {}).get(s)
        if rec:
            for k, v in rec.items():
                out.loc[out.index[i], k] = v
    return out


def _fund_asof(fund: pd.DataFrame, date: str) -> dict:
    """公告日 <= date 的最新基本面。"""
    if fund is None or fund.empty:
        return {}
    sub = fund[fund["announce_date"].astype(str) <= str(date)]
    if sub.empty:
        return {}
    return _fund.features(sub)


def _snapshot_features(snapshot: pd.DataFrame, symbol: str) -> dict:
    if snapshot is None or snapshot.empty:
        return {}
    rows = snapshot[snapshot["symbol"] == symbol]
    if rows.empty:
        return {}
    r = rows.iloc[-1]
    out = {}
    for col, key in (("change_pct", "f_change_pct_today"), ("turnover_rate", "f_turnover_today")):
        v = r.get(col)
        if v is not None and pd.notna(v):
            out[key] = float(v)
    return out


def _index_ret_map(index_bars: pd.DataFrame | None) -> dict[str, dict[str, float]]:
    """沪深300 as-of 收益映射：{date: {"ret5":..., "ret20":..., "ret60":...}}。"""
    if index_bars is None or index_bars.empty:
        return {}
    df = index_bars.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d")
    df = df.sort_values("trade_date").reset_index(drop=True)
    close = df["close"].astype(float)
    out: dict[str, dict[str, float]] = {}
    for i, d in enumerate(df["trade_date"]):
        rec = {}
        for n in (5, 20, 60):
            if i >= n and close.iloc[i - n] > 0:
                rec[f"ret{n}"] = float(close.iloc[i] / close.iloc[i - n] - 1)
        out[d] = rec
    return out


def _add_relative(row: dict, date: str, index_map: dict[str, dict[str, float]]) -> None:
    """相对指数动量特征：个股收益 − 沪深300 同期收益（同一 as-of 日期）。"""
    idx = index_map.get(date)
    if not idx:
        return
    for n in (5, 20, 60):
        k, ik = f"f_ret_{n}", f"ret{n}"
        if k in row and row[k] is not None and ik in idx:
            row[f"f_rel_ret_{n}"] = row[k] - idx[ik]


def _add_cross_sectional(df: pd.DataFrame) -> pd.DataFrame:
    """横截面分位特征：每个特征按日分组做 rank(pct=True)。

    关键防泄漏点：分组键是 date，同一天内的所有股票构成截面，
    分位排名只依赖当天 <=T 的数据，天然满足 as-of 约束。
    批量与逐点共用（逐点入口为单日截面，效果一致）。
    """
    if df.empty:
        return df
    out = df.copy()
    feats = feature_columns(out)
    if not feats:
        return out
    for col in feats:
        # 忽略本来就接近常数的列（分位无信息），避免生成 0.5 满天飞
        n_unique = out[col].nunique()
        if n_unique <= 1:
            continue
        grouped = out.groupby("date", sort=True)[col]
        # rank(pct=True) 缺失值保持 NaN
        cs = grouped.rank(pct=True, na_option="keep")
        if cs.isna().all():
            continue
        # float32：大表内存减半（545 万行场景必需）
        out[f"f_cs_{col}"] = cs.astype("float32")
    return out


def _add_board_flags(df: pd.DataFrame) -> pd.DataFrame:
    """板块指示特征：科创板(688/689)/创业板(300/301/302)/主板，供模型学习板块差异。

    纯函数式、无未来信息（板块由代码前缀静态决定）。
    """
    if df.empty or "symbol" not in df.columns:
        return df
    out = df.copy()
    syms = out["symbol"].astype(str)
    out["f_is_688"] = syms.str.startswith(("688", "689")).astype(int)
    out["f_is_300"] = syms.str.startswith(("300", "301", "302")).astype(int)
    return out


def _add_industry_cs(df: pd.DataFrame,
                     industry_map: dict[str, str] | None = None) -> pd.DataFrame:
    """行业内截面分位特征（P1-7）：按 (date, industry) 分组对关键特征做 rank(pct)。

    行业为静态分类（无未来信息），分组与 _add_cross_sectional 同款 as-of 纪律；
    无行业映射时不生成列，行为与旧版一致。另输出 f_industry_code 供 LGB categorical。
    """
    if not industry_map or df.empty or "symbol" not in df.columns:
        return df
    out = df.copy()
    ind = out["symbol"].astype(str).map(industry_map).fillna("未知")
    for col in _INDUSTRY_NEUTRAL_COLS:
        if col in out.columns and out[col].nunique() > 1:
            cs = out.groupby(["date", ind], sort=False)[col].rank(
                pct=True, na_option="keep")
            if cs.notna().any():
                out[f"f_cs_ind_{col[2:]}"] = cs
    out["f_industry_code"] = ind.astype("category").cat.codes.astype("float32")
    return out


def compute_features(asof: datetime, view: PointInTimeView,
                     universe: Sequence[str], feature_version: str,
                     workers: int | None = None,
                     sentiment_by_date: dict | None = None,
                     industry_map: dict[str, str] | None = None) -> pd.DataFrame:
    """对 universe 内每只股票计算截至 asof 的特征（逐决策点）。

    性能：批量加载日线/基本面（一次 SQL，消除逐股往返）。逐股计算保持串行——
    实测 ThreadPoolExecutor 因 GIL 反而更慢（~0.8x），workers 参数保留兼容但默认串行。
    sentiment_by_date: 可选情绪快照（资金流/涨停/龙虎榜），默认 None 不附加。
    industry_map: 可选 {symbol: 行业}（P1-7），生成行业内截面分位特征。
    """
    snapshot = view.snapshot()
    index_map = _index_ret_map(view.market_index("000300"))
    # 批量取数（消除逐股 SQL 往返）
    bars_map = view.bars_bulk_map(universe)
    fund_map = view.fundamentals_bulk_map(list(bars_map.keys()))
    fund_lookups = {sym: _fund_lookup(fd) for sym, fd in fund_map.items()}

    def _one(symbol: str) -> dict | None:
        try:
            bars = bars_map.get(symbol)
            if bars is None or bars.empty:
                return None
            fb = _tech.features_bulk(bars)
            if fb.empty:
                return None
            last = fb.iloc[-1]
            date = str(pd.to_datetime(bars["trade_date"]).iloc[-1].date())
            row = {"symbol": symbol, "date": date,
                   **{c: (None if pd.isna(v) else float(v))
                      for c, v in last.items() if c != "trade_date"}}
            row.update({f"f_{k}": v for k, v in _fund_asof_fast(fund_lookups.get(symbol), date).items()})
            row.update(_snapshot_features(snapshot, symbol))
            _add_relative(row, date, index_map)
            return row
        except Exception as e:  # noqa: BLE001
            logger.warning("特征计算失败 %s: %s", symbol, e)
            return None

    rows: list[dict] = []
    for sym in universe:
        r = _one(sym)
        if r is not None:
            rows.append(r)
    df = pd.DataFrame(rows)
    df = _add_cross_sectional(df)
    df = _add_board_flags(df)
    df = _add_sentiment(df, sentiment_by_date or {})
    df = _add_industry_cs(df, industry_map)
    df = _neutralize_snapshot_features(df)
    # 大表内存控制：全部数值特征列转 float32（545 万行 × 250 列场景必需）
    df = _to_float32(df)
    df.attrs["feature_version"] = feature_version
    return df


def _neutralize_snapshot_features(df: pd.DataFrame) -> pd.DataFrame:
    """快照特征横截面中性化（8-3 横跳治本）：f_change_pct_today/f_turnover_today
    减当日全市场均值——模型输出对市场整体涨跌敏感导致原始分分布随时段漂移，
    相对分位随之剧变（实测 605566 两时点原始分 0.2529 不变但归一化 0.998→0.006）。
    中性化后模型学的是相对市场的强弱而非市场整体状态，跨时段稳定。
    注意：训练与实盘同一实现（防实现偏斜），需重训后生效。"""
    if df.empty:
        return df
    for col in ("f_change_pct_today", "f_turnover_today"):
        if col in df.columns:
            m = df.groupby("date")[col].transform("mean")
            df[col] = (df[col] - m).astype("float32")
    return df


def _to_float32(df: pd.DataFrame) -> pd.DataFrame:
    """数值列统一转 float32（大表内存减半；symbol/date 等非数值列不动）。"""
    if df.empty:
        return df
    num_cols = [c for c in df.columns
                if c not in ("symbol", "date") and df[c].dtype.kind in "fiub"]
    if num_cols:
        df[num_cols] = df[num_cols].astype("float32")
    return df


def _fund_lookup(fund: pd.DataFrame | None):
    """预构建公告日 as-of 查找表：返回 (announce_dates, raw_rows)。

    不再为每行预计算 features（原实现对每股 ~36 行各调一次 features，
    而实际只取最新公告行）——改为存原始行，_fund_asof_fast 命中后再算。
    """
    if fund is None or fund.empty:
        return None
    f = fund.sort_values("announce_date")
    announce = pd.to_datetime(f["announce_date"]).values
    raw = [r for _, r in f.iterrows()]
    return announce, raw


def _fund_asof_fast(lookup, date: str) -> dict:
    if lookup is None:
        return {}
    announce, raw_rows = lookup
    pos = int(np.searchsorted(announce, np.datetime64(date), side="right")) - 1
    if pos < 0:
        return {}
    return _fund.features(raw_rows[pos].to_frame().T)


def _bulk_one_serial(symbol: str, bars: pd.DataFrame | None,
                     fund: pd.DataFrame | None, index_map: dict) -> list[dict]:
    """单只股票的批量特征行（串行实现，显式传参）。"""
    if bars is None or bars.empty or symbol == "000300":
        return []
    fb = _tech.features_bulk(bars)
    if fb.empty:
        return []
    lookup = _fund_lookup(fund)
    dates = pd.to_datetime(fb["trade_date"]).dt.strftime("%Y-%m-%d").tolist()
    out: list[dict] = []
    for i, r in enumerate(fb.itertuples(index=False)):
        row = {"symbol": symbol, "date": dates[i],
               **{c: (None if pd.isna(v) else float(v))
                  for c, v in r._asdict().items() if c != "trade_date"}}
        row.update({f"f_{k}": v for k, v in _fund_asof_fast(lookup, dates[i]).items()})
        _add_relative(row, dates[i], index_map)
        out.append(row)
    return out


def compute_features_bulk(bars_by_symbol: dict[str, pd.DataFrame],
                          fund_by_symbol: dict[str, pd.DataFrame],
                          feature_version: str,
                          index_bars: pd.DataFrame | None = None,
                          workers: int | None = None,
                          sentiment_by_date: dict | None = None,
                          industry_map: dict[str, str] | None = None) -> pd.DataFrame:
    """离线批量特征表（训练/回测用）。与 compute_features 逐点结果一致。

    ProcessPool 并行（pandas/numpy 计算释放 GIL，多进程对 CPU 密集的
    features_bulk 有效）。每只股票的日线/基本面数据经 initializer 传入，
    避免每任务重复 pickling 大 DataFrame。
    sentiment_by_date: 可选情绪快照，默认 None 不附加（历史段无快照）。
    industry_map: 可选 {symbol: 行业}（P1-7），生成行业内截面分位特征。
    """
    index_map = _index_ret_map(index_bars)
    syms = [sym for sym, bars in bars_by_symbol.items()
            if bars is not None and not bars.empty and sym != "000300"]
    if not syms:
        return pd.DataFrame()

    # 串行实现（最可靠）：ProcessPool 在 Windows + 大数据下反复 OOM/死锁
    # （每 worker pickle 全量数据；本机 16GB 无法承载 5533 只 × 5 年）。
    # 批量 bars 加载已消除 SQL 往返，串行特征 5132 只约 5-10 分钟，可接受。
    rows: list[dict] = []
    for sym in syms:
        rows.extend(_bulk_one_serial(sym, bars_by_symbol.get(sym),
                                     fund_by_symbol.get(sym), index_map))
    df = pd.DataFrame(rows)
    df = _add_cross_sectional(df)
    df = _add_board_flags(df)
    df = _add_sentiment(df, sentiment_by_date or {})
    df = _add_industry_cs(df, industry_map)
    df = _neutralize_snapshot_features(df)
    # 大表内存控制：全部数值特征列转 float32（545 万行 × 250 列场景必需）
    df = _to_float32(df)
    df.attrs["feature_version"] = feature_version
    return df
