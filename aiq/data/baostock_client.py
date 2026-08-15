"""baostock 财务数据源（免费、无 token，提供公告日 pubDate）。

东财财务接口在本机被封锁，改用 baostock 提供季度财报（ROE/净利增速/营收增速等），
按公告日（pubDate）对齐，满足防未来函数要求。
"""

from __future__ import annotations

import logging
import threading

import pandas as pd

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_logged_in = False


def _ensure_login() -> None:
    global _logged_in
    if _logged_in:
        return
    import baostock as bs
    with _lock:
        if _logged_in:
            return
        lg = bs.login()
        if lg.error_code != "0":
            raise RuntimeError(f"baostock 登录失败: {lg.error_msg}")
        _logged_in = True


def _bs_code(symbol: str) -> str:
    """A 股代码 → baostock 格式（sh./sz.）。"""
    return ("sh." if symbol.startswith("6") else "sz.") + symbol


def _query_df(fn, *args, **kwargs) -> pd.DataFrame:
    _ensure_login()
    import baostock as bs
    rs = fn(*args, **kwargs)
    fields = []
    rows = []
    while rs.error_code == "0" and rs.next():
        if not fields:
            fields = list(rs.fields)
        rows.append(rs.get_row_data())
    if rs.error_code != "0":
        logger.warning("baostock 查询失败: %s", rs.error_msg)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows, columns=fields)


def fetch_daily(symbol: str, start: str, end: str) -> pd.DataFrame:
    """日线（前复权 adjustflag=2）。独立 TCP 通道，不受 HTTP fake-IP/限流影响。

    返回列：symbol/trade_date/open/high/low/close/volume/amount。
    注意：baostock 当日数据收盘后较晚才更新（滞后一天常见），
    适合补历史与降级兜底。
    """
    import baostock as bs
    code = _bs_code(symbol)
    df = _query_df(bs.query_history_k_data_plus,
                   code=code,
                   fields="date,open,high,low,close,volume,amount",
                   start_date=str(start)[:10],
                   end_date=str(end)[:10],
                   frequency="d", adjustflag="2")
    if df.empty:
        return df
    df = df.rename(columns={"date": "trade_date"})
    df["symbol"] = symbol
    for col in ("open", "high", "low", "close", "volume", "amount"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[["symbol", "trade_date", "open", "high", "low", "close", "volume", "amount"]]


def fetch_valuation(symbol: str, start: str, end: str) -> pd.DataFrame:
    """逐日估值（peTTM/pbMRQ/psTTM/换手率）——填补 fundamental 里 pe/pb 全 NULL 的缺口。

    返回列：symbol/trade_date/pe_ttm/pb_mrq/ps_ttm/turnover_rate。
    注意：baostock 无历史市值字段；市值由调用方用换手率+成交额反推或忽略。
    逐日估值按 trade_date 对齐（与 fundamental 按 announce_date 对齐的季度财务
    语义不同，需单独存储，不能塞进 fundamental 表——见 daily_valuation 表）。
    """
    import baostock as bs
    code = _bs_code(symbol)
    df = _query_df(bs.query_history_k_data_plus,
                   code=code,
                   fields="date,peTTM,pbMRQ,psTTM,turn",
                   start_date=str(start)[:10],
                   end_date=str(end)[:10],
                   frequency="d", adjustflag="3")
    if df.empty:
        return df
    df = df.rename(columns={"date": "trade_date", "peTTM": "pe_ttm",
                            "pbMRQ": "pb_mrq", "psTTM": "ps_ttm",
                            "turn": "turnover_rate"})
    df["symbol"] = symbol
    for col in ("pe_ttm", "pb_mrq", "ps_ttm", "turnover_rate"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # baostock 估值缺失用 0/NaN 表示，统一为 NaN
    df = df.replace(0.0, pd.NA)
    return df[["symbol", "trade_date", "pe_ttm", "pb_mrq", "ps_ttm", "turnover_rate"]]


def fetch_profit_growth(symbol: str, years: int = 4) -> pd.DataFrame:
    """近 years 年的季度盈利/成长数据（带公告日 pubDate）。

    返回列：announce_date(pubDate), report_date(statDate), roeAvg, npMargin,
    YOYNI(净利同比), YOYEquity, YOYAsset, epsTTM
    """
    import baostock as bs
    code = _bs_code(symbol)
    frames = []
    year = pd.Timestamp.now().year
    for y in range(year - years, year + 1):
        for q in (4, 3, 2, 1):
            try:
                df = _query_df(bs.query_profit_data, code=code, year=y, quarter=q)
                if not df.empty:
                    frames.append(df)
            except Exception as e:  # noqa: BLE001
                logger.warning("baostock 财务查询失败 %s %sQ%s: %s", code, y, q, e)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    keep = {c: c for c in ("pubDate", "statDate", "roeAvg", "npMargin", "epsTTM") if c in out.columns}
    out = out[list(keep)]
    out = out.rename(columns={"pubDate": "announce_date", "statDate": "report_date"})
    out["symbol"] = symbol
    out = out[pd.to_datetime(out["announce_date"], errors="coerce").notna()]
    return out.drop_duplicates(subset=["announce_date", "report_date"]).sort_values("announce_date")
