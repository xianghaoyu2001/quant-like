"""akshare 接口封装：统一重试/降级/字段归一化。

东财接口为第一选择；失败时调用 provider.py 的腾讯/新浪兜底实现。
所有返回字段统一为英文小写命名。
"""

from __future__ import annotations

import logging
import time
from typing import Callable, TypeVar

import pandas as pd

logger = logging.getLogger(__name__)

T = TypeVar("T")

_RETRY = 3
_SLEEP = 2.0


def _is_conn_error(e: Exception) -> bool:
    """连接层错误（DNS 劫持/代理不可达/超时）：重试无意义，快速失败降级。"""
    import requests
    for cls in (requests.exceptions.ProxyError,
                requests.exceptions.ConnectTimeout,
                requests.exceptions.ConnectionError):
        if isinstance(e, cls):
            return True
    return False


def _retry(fn: Callable[[], T], what: str, retries: int = _RETRY, sleep: float = _SLEEP) -> T:
    last: Exception | None = None
    for i in range(retries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - akshare 抛各种异常
            last = e
            if _is_conn_error(e):
                # 网络层失败（本机 fake-IP/代理问题）：不再重试，立即降级
                logger.warning("%s 连接失败（不重试，直接降级）: %s", what,
                               str(e)[:120])
                raise RuntimeError(f"{what} 连接失败: {e}") from e
            logger.warning("%s 第 %d 次失败: %s", what, i + 1, e)
            time.sleep(sleep * (i + 1))
    raise RuntimeError(f"{what} 重试 {retries} 次仍失败: {last}")


class AkshareClient:
    """akshare 数据客户端（akshare 为延迟导入，避免重依赖）。"""

    def __init__(self):
        import akshare as ak  # 延迟导入
        self.ak = ak

    # ---------- 实时全市场快照 ----------
    def get_spot_snapshot(self) -> pd.DataFrame:
        """东财全市场快照（含科创板）。失败时降级腾讯/新浪。"""
        df = _retry(lambda: self.ak.stock_zh_a_spot_em(), "全市场快照(东财)")
        return df

    # ---------- 历史日线（前复权） ----------
    def get_daily_hist(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        df = _retry(
            lambda: self.ak.stock_zh_a_hist(
                symbol=symbol, period="daily", start_date=start, end_date=end, adjust="qfq"),
            f"日线 {symbol}")
        return df

    # ---------- 个股新闻 ----------
    def get_news(self, symbol: str) -> pd.DataFrame:
        df = _retry(lambda: self.ak.stock_news_em(symbol=symbol), f"新闻 {symbol}")
        return df

    # ---------- 财务指标 ----------
    def get_financial_indicators(self, symbol: str) -> pd.DataFrame:
        df = _retry(
            lambda: self.ak.stock_financial_analysis_indicator(symbol=symbol),
            f"财务指标 {symbol}")
        return df

    # ---------- 指数日线 ----------
    def get_index_daily(self, symbol: str) -> pd.DataFrame:
        df = _retry(lambda: self.ak.stock_zh_index_daily(symbol=symbol), f"指数 {symbol}")
        return df

    # ---------- 交易日历 ----------
    def get_trade_calendar(self) -> list[str]:
        df = _retry(lambda: self.ak.tool_trade_date_hist_sina(), "交易日历")
        col = df.columns[0]
        return sorted(df[col].astype(str).tolist())
