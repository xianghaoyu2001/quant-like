"""情绪/资金流数据源：个股资金流即时、涨停板池、龙虎榜。

东财 CDN 封锁背景下实测可用：
- stock_fund_flow_individual（资金流即时，全市场 5197 行/17s）
- stock_zt_pool_em（涨停板行情，99 行/0.5s，含涨停统计/封板时间/炸板次数）
- stock_lhb_detail_em（龙虎榜，468 行/1.2s）

注意：资金流历史接口（stock_individual_fund_flow）走 push2his 被封锁，
历史只能靠每日收盘增量累计。
"""

from __future__ import annotations

import logging
import time
from datetime import datetime

import pandas as pd

logger = logging.getLogger(__name__)

_RETRIES = 3
_TIMEOUT = 30


def _retry(fn, *args, **kwargs):
    for attempt in range(_RETRIES):
        try:
            return fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            if attempt == _RETRIES - 1:
                raise
            logger.warning("情绪数据源调用失败（%d/%d）: %s", attempt + 1, _RETRIES, e)
            time.sleep(2 * (attempt + 1))
    return None


def _today_str() -> str:
    return datetime.now().strftime("%Y%m%d")


def _norm_symbol(v) -> str:
    return str(v).zfill(6)


def _parse_amount(v) -> float | None:
    """解析带单位的金额字符串（'1.26万'/'3.35亿'/'-8306.28万'）→ 元。"""
    if v is None or pd.isna(v):
        return None
    s = str(v).strip()
    if not s:
        return None
    mult = 1.0
    if s.endswith("亿"):
        mult = 1e8
        s = s[:-1]
    elif s.endswith("万"):
        mult = 1e4
        s = s[:-1]
    try:
        return float(s) * mult
    except ValueError:
        return None


def _parse_pct(v) -> float | None:
    """解析带 % 的百分比字符串 → 数值（如 '3.72%' → 3.72）。"""
    if v is None or pd.isna(v):
        return None
    s = str(v).strip().rstrip("%")
    try:
        return float(s)
    except ValueError:
        return None


def fetch_fund_flow() -> pd.DataFrame:
    """全市场个股资金流即时快照 → 规范化 DataFrame。

    注意：本机 akshare 版本的 stock_fund_flow_individual(symbol="即时") 返回
    ["序号","股票代码","股票简称","最新价","涨跌幅","换手率","流入资金","流出资金",
     "净额","成交额"]（无主力/超大单/大单细分），净额即当日资金净流入。
    列名带 "-净额" 细分的版本仅在特定 akshare 版本存在——做双列名兼容。
    """
    import akshare as ak
    df = _retry(ak.stock_fund_flow_individual, symbol="即时")
    if df is None or df.empty:
        return pd.DataFrame()
    cols = {str(c).strip(): c for c in df.columns}
    def _col(key: str) -> pd.Series:
        c = cols.get(key)
        if c is None:
            return pd.Series([None] * len(df), index=df.index)
        return df[c]

    if "主力净流入-净额" in cols:
        main_net = _col("主力净流入-净额").map(_parse_amount)
        super_large = _col("超大单净流入-净额").map(_parse_amount)
        large = _col("大单净流入-净额").map(_parse_amount)
    else:
        # 兼容版本：净额=当日净流入，流入/流出=资金进出
        main_net = _col("净额").map(_parse_amount)
        super_large = pd.Series([None] * len(df), index=df.index)
        large = pd.Series([None] * len(df), index=df.index)
    out = pd.DataFrame({
        "symbol": df[cols["股票代码"]].map(_norm_symbol),
        "change_pct": _col("涨跌幅").map(_parse_pct),
        "main_net": main_net,
        "super_large_net": super_large,
        "large_net": large,
        "turnover_rate": _col("换手率").map(_parse_pct),
        "amount": _col("成交额").map(_parse_amount),
    })
    return out.dropna(subset=["symbol"])


def fetch_limit_up_pool(date: str | None = None) -> pd.DataFrame:
    """涨停板池（可指定历史日期，P1-10）→ 规范化 DataFrame（含连板统计/封板时间）。"""
    import akshare as ak
    df = _retry(ak.stock_zt_pool_em, date=date or _today_str())
    if df is None or df.empty:
        return pd.DataFrame()
    cols = {str(c).strip(): c for c in df.columns}

    def _t(v) -> str | None:
        if v is None or pd.isna(v):
            return None
        s = str(v).strip()
        return s if len(s) == 6 else None

    out = pd.DataFrame({
        "symbol": df[cols["代码"]].map(_norm_symbol),
        "change_pct": _num(df, cols, "涨跌幅"),
        "latest_price": _num(df, cols, "最新价"),
        "turnover_rate": _num(df, cols, "换手率"),
        "first_limit_time": df[cols["首次封板时间"]].map(_t),
        "last_limit_time": df[cols["最后封板时间"]].map(_t),
        "open_times": _num(df, cols, "炸板次数"),
        "limit_stat": df[cols["涨停统计"]].astype(str),
        "flow_amt": _num(df, cols, "封板资金"),
    })
    out["is_zt"] = 1
    return out.dropna(subset=["symbol"])


def fetch_lhb(start_date: str, end_date: str) -> pd.DataFrame:
    """区间龙虎榜明细 → 规范化 DataFrame。"""
    import akshare as ak
    df = _retry(ak.stock_lhb_detail_em, start_date=start_date, end_date=end_date)
    if df is None or df.empty:
        return pd.DataFrame()
    cols = {str(c).strip(): c for c in df.columns}
    # 日期列可能是 "日期" 或 "上榜日"
    date_col = cols.get("日期") or cols.get("上榜日")
    if date_col is None:
        return pd.DataFrame()
    out = pd.DataFrame({
        "trade_date": df[date_col].astype(str).str[:10],
        "symbol": df[cols["代码"]].map(_norm_symbol),
        "name": df[cols["名称"]].astype(str),
        "change_pct": _num(df, cols, "涨跌幅"),
        "close_price": _num(df, cols, "收盘价"),
        "net_buy": _num(df, cols, "龙虎榜净买额"),
        "buy_amt": _num(df, cols, "龙虎榜买入额"),
        "sell_amt": _num(df, cols, "龙虎榜卖出额"),
    })
    return out.dropna(subset=["symbol", "trade_date"])


def _num(df: pd.DataFrame, cols: dict, key: str):
    c = cols.get(key)
    if c is None:
        return pd.Series([None] * len(df), index=df.index)
    return pd.to_numeric(df[c], errors="coerce")
