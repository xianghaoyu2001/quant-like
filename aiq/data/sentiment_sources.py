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
    """全市场个股资金流即时快照（**同花顺口径**）→ 规范化 DataFrame。

    注意：本机 akshare 版本的 stock_fund_flow_individual(symbol="即时") 返回
    ["序号","股票代码","股票简称","最新价","涨跌幅","换手率","流入资金","流出资金",
     "净额","成交额"]（无主力/超大单/大单细分），净额即当日资金净流入（**总净额**，
     `source='ths'`）。列名带 "-净额" 细分的版本仅在特定 akshare 版本存在——做双列名兼容。

    P（2026-10-23 A 审计 P1-3）：本函数写出的 `main_net` 是**总净额**，与历史
    （2021-07 起，新浪 `r0_net+r1_net` = 主力净额）不是同一口径。2026-09-14 起
    日更切到本函数后，`super_large_net`/`large_net` 覆盖率从 100% 掉到 0%，形成
    跨期口径断裂。现在每行带 `source` 标注来源，并有 `fetch_fund_flow_sina()`
    作为同口径（主力）通道；日更按 1/5 市场轮转把全库逐步收敛到新浪口径。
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
    out["source"] = "ths"
    return out.dropna(subset=["symbol"])


# ---------------------------------------------------------------------------
# 新浪资金流（主力口径，与 2021-07 起的库内历史同源）
# ---------------------------------------------------------------------------
_SINA_SESSION = None  # 复用连接（轮转日更 1/5 市场，避免每次建 TLS）
FUND_FLOW_SINA_URL = ("https://vip.stock.finance.sina.com.cn/quotes_service/api/"
                      "json_v2.php/MoneyFlow.ssl_qsfx_lscjfb")
FUND_FLOW_COLUMNS = ["trade_date", "symbol", "main_net", "super_large_net",
                     "large_net", "change_pct", "source"]

# 四写点（日更同花顺 / 日更轮转新浪 / 回填脚本 / 新浪深历史脚本）共用同一写入语义：
#   - main_net/super_large_net/large_net/change_pct/source 由本次写入覆盖；
#   - turnover_rate/amount 用 COALESCE 保留其它源已填的值（同花顺独家提供这两列）。
FUND_FLOW_UPSERT_SQL = (
    "INSERT INTO fund_flow_daily(trade_date, symbol, main_net, super_large_net, "
    "large_net, change_pct, turnover_rate, amount, source) "
    "VALUES(?,?,?,?,?,?,NULL,NULL,?) "
    "ON CONFLICT(trade_date, symbol) DO UPDATE SET "
    "main_net=excluded.main_net, super_large_net=excluded.super_large_net, "
    "large_net=excluded.large_net, "
    "change_pct=COALESCE(excluded.change_pct, fund_flow_daily.change_pct), "
    "turnover_rate=COALESCE(excluded.turnover_rate, fund_flow_daily.turnover_rate), "
    "amount=COALESCE(excluded.amount, fund_flow_daily.amount), "
    "source=excluded.source"
)


def _sina_daima(symbol: str) -> str:
    """新浪 `daima` 参数：sh/sz/**bj** 前缀。

    920xxx（北交所）必须以 `bj` 开头 —— 旧实现用 `startswith(("6","9"))` 判沪市，
    把 920 当成 `sh920000`，新浪返回 504/空，331 只北交所静默失败（2026-10-23 实测）。
    """
    s = str(symbol)
    if s.startswith(("4", "8", "920")):
        return "bj" + s
    if s.startswith(("6", "9")):
        return "sh" + s
    return "sz" + s


def fetch_fund_flow_sina(symbol: str, start: str, *, num: int = 60,
                         timeout: int = 25, session=None) -> pd.DataFrame:
    """单只股票的资金流历史（新浪 `ssl_qsfx_lscjfb`）→ 规范化 DataFrame。

    口径（与库内 2021-07 起的历史一致）：`main_net = r0_net + r1_net`（主力净额 =
    特大单 + 大单），`super_large_net = r0_net`、`large_net = r1_net`，
    `change_pct = changeratio × 100`。**不提供** turnover_rate / amount。

    返回列：`FUND_FLOW_COLUMNS`（trade_date/symbol/main_net/super_large_net/
    large_net/change_pct/source），按日期升序、只含 `>= start` 的行。
    """
    import json as _json

    global _SINA_SESSION
    sess = session
    if sess is None:
        import requests
        sess = _SINA_SESSION or requests.Session()
        _SINA_SESSION = sess
    r = sess.get(FUND_FLOW_SINA_URL,
                 params={"page": 1, "num": num, "sort": "opendate", "asc": "0",
                         "daima": _sina_daima(symbol)},
                 headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                          "Referer": "https://finance.sina.com.cn"},
                 timeout=timeout)
    if r.status_code != 200 or not r.text.startswith("["):
        raise RuntimeError(f"新浪资金流 HTTP {r.status_code} / 非JSON响应")
    rows = _json.loads(r.text) or []
    out: list[tuple] = []
    for x in rows:
        d = x.get("opendate") or ""
        if d < start:
            continue
        try:
            r0 = float(x.get("r0_net") or 0)
            r1 = float(x.get("r1_net") or 0)
            chg = x.get("changeratio")
            out.append((d, symbol, r0 + r1, r0, r1,
                        float(chg) * 100 if chg not in (None, "") else None, "sina"))
        except (TypeError, ValueError):
            continue
    if not out:
        return pd.DataFrame(columns=FUND_FLOW_COLUMNS)
    return pd.DataFrame(sorted(out), columns=FUND_FLOW_COLUMNS)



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
