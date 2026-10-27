"""逐日估值数据（akshare 百度接口）：pe_ttm / pb_mrq 抓取与每周自动回补。

- 每日增量（pb/换手/流通市值，快照口径）由 incremental.update_valuation_snapshot
  在 daily_update 里负责——口径与新浪回填一致。
- 本模块负责 **pe_ttm / ps_ttm（百度源）** 的回补：调度器周日 22:30 自动跑
  （spec: valuation_backfill），scripts/fetch_valuation.py 全量回填共用同一
  抓取函数（单一实现）——pe/ps 不再依赖手动，估值特征彻底无人化。
"""

from __future__ import annotations

import logging
import time as _time

import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 写入口径归一（A1，2026-10-27 t1 数据审计 P0-1：f_turnover 量纲 100 倍）
# ---------------------------------------------------------------------------
# DB 口径：daily_valuation.turnover_rate 是**小数**（0.0079 = 0.79%）。
# baostock 的 turn 是**百分数**（0.79 = 0.79%）。2026-08-17 起 scripts/fetch_valuation.py
# 的 --source baostock 分支把 turn 原样写进小数口径表 → 实盘 f_turnover 与训练差
# 100 倍，被 scaler+clip 压成常数（该列主 seed gain 11.68%，top-2 特征失效）。
# 这里登记"百分数口径"的源，是写入路径的唯一换算点；新增源必须在此登记。
_PERCENT_TURNOVER_SOURCES = frozenset({"baostock"})


def to_db_turnover_units(df: pd.DataFrame | None, source: str) -> pd.DataFrame | None:
    """把某源估值数据的换手率归一到 DB 的小数口径（其它列不动，幂等）。

    A1（2026-10-27 t1 数据审计 P0-1）：baostock turn 是百分数 → /100。
    akshare 新浪 turnover 本身即小数，不在此列表（原样返回）。
    """
    if df is None or getattr(df, "empty", True):
        return df
    if str(source) not in _PERCENT_TURNOVER_SOURCES:
        return df
    if "turnover_rate" not in getattr(df, "columns", ()):
        return df
    out = df.copy()
    out["turnover_rate"] = pd.to_numeric(
        out["turnover_rate"], errors="coerce") / 100.0
    return out


def fetch_valuation_akshare(symbol: str, start: str, end: str) -> pd.DataFrame:
    """akshare 百度接口逐日估值 → DataFrame(symbol, trade_date, pe_ttm, pb_mrq)。"""
    import akshare as ak

    def _one(indicator: str) -> pd.DataFrame:
        df = ak.stock_zh_valuation_baidu(symbol=symbol, indicator=indicator,
                                         period="全部")
        if df is None or df.empty or "date" not in df.columns or "value" not in df.columns:
            return pd.DataFrame(columns=["date", "value"])
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        return df[(df["date"] >= start) & (df["date"] <= end)]

    pe = _one("市盈率(TTM)")
    pb = _one("市净率")
    if pe.empty and pb.empty:
        return pd.DataFrame()
    out = pd.DataFrame({"symbol": [symbol] * 0})
    if not pe.empty:
        out = pe.rename(columns={"value": "pe_ttm"})
    if not pb.empty:
        pb = pb.rename(columns={"value": "pb_mrq"})
        out = pb if out.empty else out.merge(pb, on="date", how="outer")
    if out.empty:
        return pd.DataFrame()
    out["symbol"] = symbol
    out["trade_date"] = out["date"]
    return out[["symbol", "trade_date", "pe_ttm", "pb_mrq"]]


def backfill_recent(store, data_version: str, workers: int = 3,
                    stale_days: int = 7, default_start: str = "2021-07-01",
                    new_symbol_start_days: int = 400, date: str | None = None) -> int:
    """把 pe_ttm/pb_mrq 补到最近（断点续传：stale_days 内已更新的 symbol 跳过）。

    全市场 ~4500 只 × ~1s / workers 线程 ≈ 25-40 分钟——排周日夜跑。
    新上市（无历史）symbol 只回补近 new_symbol_start_days 天。
    返回写入行数。
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from aiq.common.timezone import now as tz_now
    today = date or tz_now().strftime("%Y-%m-%d")

    symbols = [r["symbol"] for r in store.query(
        "SELECT symbol FROM instrument WHERE status='active'")]
    if not symbols:
        symbols = [r["symbol"] for r in store.query(
            "SELECT DISTINCT symbol FROM daily_bar WHERE data_version=? "
            "GROUP BY symbol HAVING COUNT(*)>900", (data_version,))]
    mx_rows = store.query(
        "SELECT symbol, MAX(trade_date) AS mx FROM daily_valuation "
        "WHERE data_version=? AND pe_ttm IS NOT NULL GROUP BY symbol", (data_version,))
    mx = {r["symbol"]: r["mx"] for r in mx_rows}
    _cutoff = (pd.Timestamp(today) - pd.Timedelta(days=stale_days)).strftime("%Y-%m-%d")
    _new_start = (pd.Timestamp(today) - pd.Timedelta(days=new_symbol_start_days)).strftime("%Y-%m-%d")

    todo: list[tuple[str, str]] = []
    for s in symbols:
        last = mx.get(s)
        if last and str(last) >= _cutoff:
            continue   # 周内已更新
        start = str(last) if last else _new_start
        todo.append((s, start))
    if not todo:
        logger.info("估值回补：全部 symbol 周内已更新，跳过（%d 只）", len(symbols))
        return 0
    logger.info("估值回补：%d/%d 只待更新（%s ~ %s，%d 线程）",
                len(todo), len(symbols), min(t[1] for t in todo), today, workers)

    done = total = 0

    def _one(args: tuple[str, str]) -> int:
        sym, start = args
        for attempt in range(3):
            try:
                v = fetch_valuation_akshare(sym, start, today)
                if v.empty:
                    return 0
                rows = v.where(v.notna(), None).to_dict("records")
                store.upsert_valuation(rows, data_version)
                return len(rows)
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    logger.warning("估值回补失败 %s: %s", sym, repr(e)[:120])
                    return 0
                _time.sleep(1 + attempt)
        return 0

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(_one, t): t[0] for t in todo}
        for fut in as_completed(futs):
            total += fut.result()
            done += 1
            if done % 500 == 0:
                logger.info("估值回补进度 %d/%d，累计 %d 行", done, len(todo), total)
    logger.info("估值回补完成：%d 只 / %d 行", done, total)
    return total
