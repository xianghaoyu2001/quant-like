"""数据源抽象：东财(akshare)优先，腾讯/新浪兜底（均已实测可达）。

统一输出字段（英文小写）：
  spot: symbol, name, price, prev_close, open, high, low, volume, amount,
        change_pct, turnover_rate, pe, pb, market_cap, float_cap
  bars: symbol, trade_date, open, high, low, close, volume, amount
  news: symbol, title, content, publish_time, source, url
"""

from __future__ import annotations

import logging
import time
from typing import Any

import pandas as pd
import requests

from aiq.data.akshare_client import AkshareClient

logger = logging.getLogger(__name__)

HEADERS = {"Referer": "https://finance.sina.com.cn"}
TIMEOUT = 15

# 腾讯实时行情字段（GBK，按 ~ 分割）
_QT_FIELDS = {
    1: "name", 2: "symbol", 3: "price", 4: "prev_close", 5: "open",
    6: "volume", 30: "quote_time", 31: "change", 32: "change_pct",
    33: "high", 34: "low", 36: "volume2", 37: "amount", 38: "turnover_rate",
    39: "pe", 41: "high2", 42: "low2", 43: "amplitude", 44: "market_cap", 45: "total_cap",
}


def _normalize_symbol(raw: str) -> str:
    """sh688981 -> 688981；688981 -> 688981。"""
    raw = raw.strip()
    if raw.lower().startswith(("sh", "sz", "bj")):
        return raw[2:]
    return raw


# 沪市指数代码（000xxx 同时是深市股票前缀——指数场景必须走 sh）
_INDEX_SH_CODES = {"000300"}
# P（2026-08-09 数据污染修复）：000001/000016 与深市股票撞车（000001=平安银行、
# 000016=深康佳）——原集合含它们导致 fetch 拉到上证指数/上证50 点位覆盖股票行情
# （daily_bar 实测 000001 出现 3809 点=上证点位，2127 行 |日收益|>21% 污染，
# 训练退化主因）。系统只用 000300 作基准，其余指数无人消费。


def _with_market(symbol: str) -> str:
    """688981 -> sh688981（腾讯/新浪格式）。
    P：指数与股票代码撞车——000300/000001/000905 是沪市指数（sh 前缀），
    误判成深市股票会导致指数 K 线恒为空（部署验收发现：000300 无法增量更新）。"""
    if symbol in _INDEX_SH_CODES:
        return "sh" + symbol
    if symbol.startswith(("600", "601", "603", "605", "688", "689")):
        return "sh" + symbol
    if symbol.startswith(("000", "001", "002", "003", "300", "301")):
        return "sz" + symbol
    if symbol.startswith(("4", "8", "92")):
        return "bj" + symbol
    return "sh" + symbol


class TencentProvider:
    """腾讯行情（qt.gtimg.cn）实时 + K线（ifzq.gtimg.cn）。"""

    def spot(self, symbols: list[str]) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        # 分块请求，避免单次 URL 过长被截断
        chunk = 100
        for i in range(0, len(symbols), chunk):
            batch = symbols[i:i + chunk]
            q = ",".join(_with_market(s) for s in batch)
            resp = requests.get(f"https://qt.gtimg.cn/q={q}", timeout=TIMEOUT)
            resp.encoding = "gbk"
            rows.extend(self._parse(resp.text))
        return pd.DataFrame(rows)

    def _parse(self, text: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for line in text.splitlines():
            if "=" not in line:
                continue
            parts = line.split('"')[1].split("~")
            if len(parts) < 40:
                continue
            def f(i: int) -> float | None:
                try:
                    return float(parts[i])
                except (ValueError, IndexError):
                    return None
            rows.append({
                "symbol": _normalize_symbol(parts[2]),
                "name": parts[1],
                "price": f(3), "prev_close": f(4), "open": f(5),
                "high": f(33), "low": f(34),
                "volume": f(6), "amount": f(37) * 1e4 if f(37) is not None else None,
                "change_pct": f(32), "turnover_rate": f(38),
                "pe": f(39), "pb": None,
                "market_cap": f(44) * 1e8 if f(44) is not None else None,
                "float_cap": f(45) * 1e8 if f(45) is not None else None,
            })
        return rows

    def daily(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        """腾讯日线，单次上限 640 根；超过则按日期段分块向前补拉。

        501/非 200（反爬限流）快速失败，由上层降级 baostock。"""
        msym = _with_market(symbol)
        rows: list[dict] = []
        seen: set[str] = set()
        cur_end = end
        for _ in range(8):  # 最多 8 段（约 5000 根日线）
            url = ("https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
                   f"?param={msym},day,{start},{cur_end},640,qfq")
            resp = requests.get(url, timeout=TIMEOUT)
            if resp.status_code != 200:
                raise RuntimeError(f"腾讯日线 HTTP {resp.status_code}（可能被限流）")
            data = resp.json()
            node = data.get("data", {}).get(msym, {})
            # P：指数接口 qfqday 键存在但为空（空 list 是真值），"or" 不会回退到 day
            # → 指数 K 线恒为空（部署验收发现：000300 无法增量更新）
            kline = node.get("qfqday") if node.get("qfqday") else (node.get("day") or [])
            if not kline:
                break
            first = kline[0][0]
            for k in kline:
                if len(k) < 6 or k[0] in seen:
                    continue
                seen.add(k[0])
                rows.append({
                    "symbol": symbol, "trade_date": k[0], "open": float(k[1]),
                    "close": float(k[2]), "high": float(k[3]), "low": float(k[4]),
                    "volume": float(k[5]) if k[5] not in ("", None) else 0.0,
                    "amount": None,
                })
            if first <= start:
                break
            # 向上一次分段：以上段首日为边界往前拉
            cur_end = first
        return pd.DataFrame(sorted(rows, key=lambda r: r["trade_date"]))


class SinaProvider:
    """新浪行情（hq.sinajs.cn，需 Referer）。"""

    def spot(self, symbols: list[str]) -> pd.DataFrame:
        q = ",".join(_with_market(s) for s in symbols)
        resp = requests.get(f"https://hq.sinajs.cn/list={q}", headers=HEADERS, timeout=TIMEOUT)
        resp.encoding = "gbk"
        rows = []
        for line in resp.text.splitlines():
            if '="' not in line:
                continue
            sym_raw = line.split('"')[0].rsplit("_", 1)[-1].split("=")[0]
            parts = line.split('"')[1].split(",")
            if len(parts) < 32:
                continue
            def f(i: int) -> float | None:
                try:
                    return float(parts[i])
                except (ValueError, IndexError):
                    return None
            prev = f(2); cur = f(3)
            rows.append({
                "symbol": _normalize_symbol(sym_raw), "name": parts[0],
                "open": f(1), "prev_close": prev, "price": cur,
                "high": f(4), "low": f(5), "volume": f(8), "amount": f(9),
                "change_pct": ((cur - prev) / prev * 100) if prev and cur else None,
                "turnover_rate": None, "pe": None, "pb": None,
                "market_cap": None, "float_cap": None,
            })
        return pd.DataFrame(rows)

    def daily(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        """新浪 K 线直连（纯 requests，无 akshare/py_mini_racer 依赖）。

        接口：quotes.sina.cn json_v2（日线 scale=240），返回标准 JSON。
        增量场景（缺最近窗口）datalen 足够；训练历史由 baostock/存量补齐。
        """
        url = "https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData"
        resp = requests.get(url, params={"symbol": _with_market(symbol),
                                         "scale": "240", "ma": "no",
                                         "datalen": "1023"},
                            headers=HEADERS, timeout=TIMEOUT)
        if resp.status_code != 200:
            raise RuntimeError(f"新浪 K 线 HTTP {resp.status_code}")
        try:
            data = resp.json()
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"新浪 K 线 JSON 解析失败: {e}") from e
        if not data:
            return pd.DataFrame()
        rows = []
        for d in data:
            day = str(d.get("day", ""))[:10]
            if day < start or day > end:
                continue
            rows.append({
                "symbol": symbol, "trade_date": day,
                "open": float(d["open"]), "high": float(d["high"]),
                "low": float(d["low"]), "close": float(d["close"]),
                "volume": float(d.get("volume") or 0), "amount": None,
            })
        return pd.DataFrame(sorted(rows, key=lambda r: r["trade_date"]))


class EmQuoteProvider:
    """东财直连抓取器（绕开被封锁的 push2 CDN 节点）。

    push2.eastmoney.com 的部分 CDN 节点在本网络不可达，改用同一 API 的
    push2delay.eastmoney.com（实测可用）；新闻用 search-api-web（实测可用）。
    """

    CLIST = "https://push2delay.eastmoney.com/api/qt/clist/get"
    NEWS = "https://np-anotice-stock.eastmoney.com/api/security/ann"

    def spot_snapshot(self) -> pd.DataFrame:
        fields = "f2,f3,f5,f6,f8,f9,f12,f14,f15,f16,f17,f18,f20,f21,f23"
        rows: list[dict] = []
        total = None
        pn = 1
        while True:
            params = {"pn": pn, "pz": 200, "po": 1, "np": 1, "fltt": 2, "invt": 2,
                      "fid": "f3", "fs": "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23,m:0+t:81+s:2048",
                      "fields": fields}
            resp = requests.get(self.CLIST, params=params, timeout=15)
            data = resp.json().get("data") or {}
            if total is None:
                total = data.get("total", 0)
            diff = data.get("diff") or []
            for d in diff:
                rows.append({
                    "symbol": str(d.get("f12", "")).zfill(6),
                    "name": d.get("f14", ""),
                    "price": _fv(d.get("f2")), "prev_close": _fv(d.get("f18")),
                    "open": _fv(d.get("f17")), "high": _fv(d.get("f15")),
                    "low": _fv(d.get("f16")),
                    "volume": _fv(d.get("f5")), "amount": _fv(d.get("f6")),
                    "change_pct": _fv(d.get("f3")), "turnover_rate": _fv(d.get("f8")),
                    "pe": _fv(d.get("f9")), "pb": _fv(d.get("f23")),
                    "market_cap": _fv(d.get("f20")), "float_cap": _fv(d.get("f21")),
                })
            if not diff or len(rows) >= (total or 0) or pn > 60:
                break
            pn += 1
        return pd.DataFrame(rows)

    def news(self, symbol: str, limit: int = 20) -> pd.DataFrame:
        """个股公告（np-anotice-stock，实测可用）。"""
        resp = requests.get(self.NEWS, params={
            "sr": -1, "page_size": limit, "page_index": 1, "ann_type": "A",
            "client_source": "web", "stock_list": symbol}, timeout=15)
        data = resp.json().get("data") or {}
        items = data.get("list") or []
        rows = []
        for it in items:
            codes = (it.get("codes") or [{}])[0]
            col = (it.get("columns") or [{}])[0]
            rows.append({
                "symbol": symbol,
                "title": it.get("title_ch") or it.get("title", ""),
                "content": f"{col.get('column_name', '')} | {it.get('display_time', '')}",
                "publish_time": (it.get("display_time") or "")[:19].replace(" ", "T"),
                "source": "eastmoney公告",
                "url": f"https://data.eastmoney.com/notices/detail/{symbol}/{it.get('art_code', '')}.html",
            })
        return pd.DataFrame(rows)


def _fv(v) -> float | None:
    if v in (None, "", "-"):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


_EM_BLOCKED = False  # 东财熔断标记：连不通就走降级链路
_EM_BLOCKED_AT = 0.0
_EM_RETRY_S = 300.0  # P（2026-08-16 P1 修复）：熔断 5 分钟后自动重试——原实现
                     # 一次瞬时失败（单股限流/超时）永久禁用东财全通道直到进程
                     # 重启，网络恢复后仍走慢路径


def _em_blocked() -> bool:
    """东财是否处于熔断窗口（窗口过后视为可重试）。"""
    return _EM_BLOCKED and (time.time() - _EM_BLOCKED_AT) < _EM_RETRY_S


def _em_trip(e: Exception) -> None:
    """触发熔断（记录时刻，供恢复窗口判断）。"""
    global _EM_BLOCKED, _EM_BLOCKED_AT
    _EM_BLOCKED = True
    _EM_BLOCKED_AT = time.time()
    logger.warning("东财通道熔断（%.0f 分钟后重试）: %s", _EM_RETRY_S / 60, e)


class DataProvider:
    """统一数据入口。东财(akshare)失败自动降级腾讯/新浪。"""

    def __init__(self, akshare: AkshareClient | None = None):
        self.ak = akshare or AkshareClient()
        self.tencent = TencentProvider()
        self.sina = SinaProvider()
        self.emq = EmQuoteProvider()

    def set_primary(self, source: str) -> None:
        """source: 'eastmoney' | 'tencent' | 'sina'（仅东财关闭时影响降级顺序）。

        手动禁用是硬熔断（不进入自动恢复窗口）。"""
        global _EM_BLOCKED, _EM_BLOCKED_AT
        if source != "eastmoney":
            _EM_BLOCKED = True
            _EM_BLOCKED_AT = float("inf")

    # ---------- 实时快照 ----------
    def spot_snapshot(self, symbols: list[str] | None = None) -> pd.DataFrame:
        # 1) 东财直连（push2delay，实测可用；含全市场完整行情）
        try:
            df = self.emq.spot_snapshot()
            if df is not None and not df.empty:
                return df
        except Exception as e:  # noqa: BLE001
            logger.warning("东财直连快照失败: %s", e)
        # 2) akshare 东财（push2 节点恢复后自动可用）
        if not _em_blocked():
            try:
                df = self.ak.get_spot_snapshot()
                if df is not None and not df.empty:
                    return _norm_em_spot(df)
            except Exception as e:  # noqa: BLE001
                _em_trip(e)
        # 3) 腾讯/新浪兜底
        if symbols is None:
            symbols = self.all_symbols()
        if not symbols:
            logger.warning("无 symbol 列表可用，返回空快照")
            return pd.DataFrame(columns=["symbol", "name", "price"])
        try:
            return self.tencent.spot(symbols)
        except Exception as e:  # noqa: BLE001
            logger.warning("腾讯快照失败，降级新浪: %s", e)
            return self.sina.spot(symbols)

    def all_symbols(self) -> list[str]:
        """尽力枚举全市场代码：东财 → 新浪代码表。"""
        global _EM_BLOCKED
        if not _em_blocked():
            try:
                df = self.ak.get_spot_snapshot()
                if df is not None and not df.empty:
                    return df["代码"].astype(str).str.zfill(6).tolist()
            except Exception as e:  # noqa: BLE001
                _em_trip(e)
        try:
            import akshare as ak
            df = ak.stock_info_a_code_name()  # 新浪来源，返回 代码/名称
            return df["code"].astype(str).str.zfill(6).tolist()
        except Exception as e:  # noqa: BLE001
            logger.warning("新浪代码表失败: %s", e)
        return []

    # ---------- 日线 ----------
    def daily_hist(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        global _EM_BLOCKED
        # P（2026-08-07 HuntDataExec）：各降级分支标记真实 source——upsert_bars
        # 的"不同源不覆盖"防护依赖 source 标签；硬编码 eastmoney 会让不复权
        # 数据（新浪直连）覆盖前复权行，除权切换点产生虚假价格断层。
        # 注意：sina 直连（self.sina.daily）返回不复权价，标记为独立 source
        # 使其只补缺失窗口、永不覆盖其它源已有行。
        if not _em_blocked():
            try:
                df = self.ak.get_daily_hist(symbol, start, end)
                if df is not None and not df.empty:
                    df.attrs["source"] = "eastmoney"
                    return _norm_em_bars(symbol, df)
            except Exception as e:  # noqa: BLE001
                _em_trip(e)
        # 新浪直连（纯 requests，无 py_mini_racer 依赖，exe 内可用）优先
        try:
            df = self.sina.daily(symbol, start, end)
            if df is not None and not df.empty:
                df.attrs["source"] = "sina_raw"   # 不复权
                return df
        except Exception as e:  # noqa: BLE001
            logger.warning("新浪直连日线失败 %s，降级 akshare 新浪: %s", symbol, str(e)[:80])
        try:
            df = self.sina_daily(symbol, start, end)
            if df is not None and not df.empty:
                df.attrs["source"] = "sina"
                return df
        except Exception as e:  # noqa: BLE001
            logger.warning("akshare 新浪日线失败 %s，降级腾讯: %s", symbol, e)
        try:
            df = self.tencent.daily(symbol, start, end)
            if df is not None and not df.empty:
                df.attrs["source"] = "tencent"
                return df
        except Exception as e:  # noqa: BLE001
            logger.warning("腾讯日线失败 %s，降级 baostock: %s", symbol, str(e)[:100])
        # baostock：独立 TCP 通道，不受 HTTP fake-IP/限流影响（8-3 事故修复）
        try:
            from aiq.data.baostock_client import fetch_daily as _bs_daily
            df = _bs_daily(symbol, start, end)
            if df is not None and not df.empty:
                df.attrs["source"] = "baostock"
                return df
        except Exception as e:  # noqa: BLE001
            logger.warning("baostock 日线失败 %s: %s", symbol, str(e)[:100])
        return pd.DataFrame()

    def sina_daily(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        """新浪日线（前复权，支持日期过滤；含 amount/turnover）。

        P（2026-08-16）：涨跌停推导移除——统一由 incremental._normalize_bars
        单点推导（prev 从库内补 + 区间自校验），此处前复权价推导必在除权日
        失真，且窗口首根覆盖问题在此无法修复。
        """
        import akshare as ak
        msym = _with_market(symbol)
        df = ak.stock_zh_a_daily(symbol=msym, start_date=start.replace("-", ""),
                                 end_date=end.replace("-", ""), adjust="qfq")
        if df is None or df.empty:
            return pd.DataFrame()
        return pd.DataFrame({
            "symbol": symbol,
            "trade_date": pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d"),
            "open": df["open"].astype(float), "high": df["high"].astype(float),
            "low": df["low"].astype(float), "close": df["close"].astype(float),
            "volume": df["volume"].astype(float),
            "amount": df["amount"].astype(float) if "amount" in df.columns else None,
        })

    # ---------- 新闻 ----------
    def news(self, symbol: str) -> pd.DataFrame:
        # 1) 东财直连新闻（search-api-web，实测可用）
        try:
            df = self.emq.news(symbol)
            if df is not None and not df.empty:
                return df
        except Exception as e:  # noqa: BLE001
            logger.warning("东财直连新闻失败 %s: %s", symbol, e)
        # 2) akshare 东财新闻（有解析 bug 时跳过）
        global _EM_BLOCKED
        if not _em_blocked():
            try:
                df = self.ak.get_news(symbol)
                if df is not None and not df.empty:
                    return _norm_em_news(symbol, df)
            except Exception as e:  # noqa: BLE001
                logger.warning("akshare 新闻失败 %s: %s", symbol, e)
        logger.warning("新闻源不可用，%s 返回空", symbol)
        return pd.DataFrame(columns=["symbol", "title", "content", "publish_time", "source", "url"])

    # ---------- 财务 ----------
    def financial_indicators(self, symbol: str) -> pd.DataFrame:
        global _EM_BLOCKED
        if not _em_blocked():
            try:
                return self.ak.get_financial_indicators(symbol)
            except Exception as e:  # noqa: BLE001
                _em_trip(e)
        return pd.DataFrame()

    # ---------- 交易日历 / 指数 ----------
    def trade_calendar(self) -> list[str]:
        return self.ak.get_trade_calendar()

    def index_daily(self, symbol: str) -> pd.DataFrame:
        try:
            df = self.ak.get_index_daily(symbol)
            if df is not None and not df.empty:
                return _norm_index_bars(symbol, df)
        except Exception as e:  # noqa: BLE001
            logger.warning("指数日线失败 %s: %s", symbol, e)
        return self.tencent.daily(symbol, "2020-01-01", "2026-12-31")


# ---------------- 东财字段归一化 ----------------

def _norm_em_spot(df: pd.DataFrame) -> pd.DataFrame:
    cols = {c: str(c).strip() for c in df.columns}
    rename = {
        "代码": "symbol", "名称": "name", "最新价": "price", "昨收": "prev_close",
        "今开": "open", "最高": "high", "最低": "low", "成交量": "volume", "成交额": "amount",
        "涨跌幅": "change_pct", "换手率": "turnover_rate", "市盈率-动态": "pe", "市净率": "pb",
        "总市值": "market_cap", "流通市值": "float_cap",
    }
    out = df.rename(columns=rename).copy()
    keep = list(rename.values())
    for c in keep:
        if c not in out.columns:
            out[c] = None
    out["symbol"] = out["symbol"].astype(str).str.zfill(6)
    return out[keep]


def _norm_em_bars(symbol: str, df: pd.DataFrame) -> pd.DataFrame:
    rename = {
        "日期": "trade_date", "开盘": "open", "收盘": "close",
        "最高": "high", "最低": "low", "成交量": "volume", "成交额": "amount",
    }
    out = df.rename(columns=rename).copy()
    out["symbol"] = symbol
    out["trade_date"] = pd.to_datetime(out["trade_date"]).dt.strftime("%Y-%m-%d")
    return out[["symbol", "trade_date", "open", "high", "low", "close", "volume", "amount"]]


def _norm_em_news(symbol: str, df: pd.DataFrame) -> pd.DataFrame:
    rename = {
        "新闻标题": "title", "新闻内容": "content", "发布时间": "publish_time",
        "文章来源": "source", "新闻链接": "url",
    }
    out = df.rename(columns=rename).copy()
    out["symbol"] = symbol
    for c in rename.values():
        if c not in out.columns:
            out[c] = ""
    out["publish_time"] = pd.to_datetime(out["publish_time"], errors="coerce")
    return out[["symbol", "title", "content", "publish_time", "source", "url"]]


def _norm_index_bars(symbol: str, df: pd.DataFrame) -> pd.DataFrame:
    rename = {"date": "trade_date", "open": "open", "high": "high",
              "low": "low", "close": "close", "volume": "volume"}
    out = df.rename(columns=rename).copy()
    out["symbol"] = symbol
    out["trade_date"] = pd.to_datetime(out["trade_date"]).dt.strftime("%Y-%m-%d")
    return out[["symbol", "trade_date", "open", "high", "low", "close", "volume"]]
