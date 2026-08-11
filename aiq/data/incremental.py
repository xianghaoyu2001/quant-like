"""盘后增量更新：日线 / 财务 / 成分股维护。"""

from __future__ import annotations

import logging
from datetime import timedelta

import pandas as pd

from aiq.data.provider import DataProvider, EmQuoteProvider
from aiq.data.sqlite_store import SqliteStore
from aiq.common.calendar import is_trade_date as _cal_is_trade_date

logger = logging.getLogger(__name__)


def prune_snapshots(store: SqliteStore, retention_days: int = 5) -> int:
    """快照保留策略（P2-4.8）：保留最近 N 天全量盘中快照，更早的按日聚合
    归档到 snapshot_daily_agg（当日高/低/均/量），再删除明细。

    每 30 分钟全市场快照 ~5800 行/次，一年可膨胀 2000 万+ 行；
    历史盘中明细对回测/归因价值有限，日级聚合足够。
    """
    from aiq.common.timezone import now as tz_now
    cutoff = (tz_now() - pd.Timedelta(days=retention_days)).strftime("%Y-%m-%d")
    try:
        store.execute(
            "CREATE TABLE IF NOT EXISTS snapshot_daily_agg("
            "trade_date TEXT NOT NULL, symbol TEXT NOT NULL,"
            "open REAL, high REAL, low REAL, close REAL,"
            "avg_price REAL, volume REAL, amount REAL,"
            "n_snapshots INTEGER, PRIMARY KEY(trade_date, symbol))")
        # 聚合 cutoff 之前的数据
        rows = store.query(
            "SELECT substr(ts,1,10) AS d, symbol, price, volume, amount "
            "FROM realtime_snapshot WHERE substr(ts,1,10)<?", (cutoff,))
        if rows:
            df = pd.DataFrame(rows)
            # P（2026-08-07 HuntDataExec）：volume/amount 是当日累计值（东财 f5/f6），
            # 求和会把日量放大 N 倍（30 分钟周期约 16 倍）——改取 last（收盘快照
            # 的累计值即当日总量）
            agg = (df.groupby(["d", "symbol"]).agg(
                open=("price", "first"), high=("price", "max"),
                low=("price", "min"), close=("price", "last"),
                avg_price=("price", "mean"), volume=("volume", "last"),
                amount=("amount", "last"), n_snapshots=("price", "size"))
                .reset_index().rename(columns={"d": "trade_date"}))
            store.executemany(
                "INSERT OR REPLACE INTO snapshot_daily_agg("
                "trade_date, symbol, open, high, low, close, avg_price, "
                "volume, amount, n_snapshots) VALUES(?,?,?,?,?,?,?,?,?,?)",
                [(r["trade_date"], r["symbol"], r["open"], r["high"], r["low"],
                  r["close"], r["avg_price"], r["volume"], r["amount"],
                  int(r["n_snapshots"])) for r in agg.to_dict("records")])
        store.execute(
            "DELETE FROM realtime_snapshot WHERE substr(ts,1,10)<?", (cutoff,))
        return len(rows)
    except Exception as e:  # noqa: BLE001
        logger.warning("快照清理失败（不阻塞更新）: %s", e)
        return 0


def _prev_trade_date(d: str) -> str:
    """向前找最近一个交易日（不含 d 本身，最多回退 15 天）。"""
    from datetime import datetime as _dt
    cur = _dt.strptime(str(d), "%Y-%m-%d").date()
    for _ in range(15):
        cur = cur - timedelta(days=1)
        if _cal_is_trade_date(cur):
            return cur.isoformat()
    return str(d)


def _fetch_realtime_valuation() -> dict[str, dict]:
    """东财实时估值（pe/pb/总市值/流通市值/换手率），一次性拉全市场。

    失败或网络不可达时返回空 dict，写入端保持 None（不改变原有行为）。
    注意：这是"当前时点"估值，近似填入报告期财务行，使 f_pe / f_pb /
    f_market_cap_log 特征在训练中可物化（真实时点估值逐日覆盖后更准确）。
    """
    try:
        snap = EmQuoteProvider().spot_snapshot()
    except Exception as e:  # noqa: BLE001
        logger.warning("实时估值快照失败，pe/pb/market_cap 保持 None: %s", e)
        return {}
    out: dict[str, dict] = {}
    for _, r in snap.iterrows():
        sym = str(r.get("symbol", "")).zfill(6)
        out[sym] = {
            "pe": r.get("pe"), "pb": r.get("pb"),
            # P（2026-08-07 HuntDataExec）：total_cap 语义=总市值，原写 float_cap
            # （f21 流通市值）→ 流通市值冒充总市值沉淀脏数据
            "market_cap": r.get("market_cap"), "total_cap": r.get("market_cap"),
            "turnover_rate": r.get("turnover_rate"),
        }
    return out


def _normalize_bars(df: pd.DataFrame) -> pd.DataFrame:
    """写入前的统一归一化（P0-3）：补齐涨跌停价与停牌标记。

    不同数据源（东财/新浪/腾讯）对 limit_up/limit_down/suspended 的覆盖
    不一致——东财/腾讯路径完全没有这些列。统一按昨收×(1±幅度) 推导
    涨跌停参考价，并按"无量+开收同价"推导停牌。
    """
    from aiq.common.constants import price_limit_ratio
    out = df.copy()
    for sym, g in out.groupby("symbol", sort=False):
        ratio = price_limit_ratio(str(sym))
        g = g.sort_values("trade_date")
        prev = g["close"].shift(1)
        if "limit_up" not in g.columns or g["limit_up"].isna().all():
            out.loc[g.index, "limit_up"] = (prev * (1 + ratio)).round(2)
        if "limit_down" not in g.columns or g["limit_down"].isna().all():
            out.loc[g.index, "limit_down"] = (prev * (1 - ratio)).round(2)
        if "suspended" not in g.columns:
            vol = pd.to_numeric(g.get("volume"), errors="coerce")
            same_price = (pd.to_numeric(g.get("open"), errors="coerce")
                          == pd.to_numeric(g.get("close"), errors="coerce"))
            susp = (vol.isna() | (vol <= 0)) & same_price
            out.loc[g.index, "suspended"] = susp.astype(int)
    # P（2026-08-04 审计 DL#2）：删除"窗口首根清空 limit_up/down"——增量更新时
    # 窗口首根=库中已有交易日（upsert REPLACE 覆盖），显式置 NULL 会覆盖已有
    # 正确值（库内实测 10334 行）；真正的首根（无前收盘）推导值天然为 NaN。
    # P（2026-08-09 数据污染修复）：前复权价格 |日收益|>100% = 绝对污染行
    # （指数覆盖/错误价格级）——直接剔除。复牌暴涨/除权跳变（10%~100%）
    # **保留**：特征侧 winsorize（clip ±3）与标签侧防护（gap/持有期/|ret|>100%）
    # 已兜底（qlib robust_zscore 标准），删除会误伤真实行情（000670 复牌 +488%）。
    out = _drop_polluted(out)
    return out


def _drop_polluted(df: pd.DataFrame) -> pd.DataFrame:
    """剔除 |close/prev_close-1| > 100% 的绝对污染行（指数覆盖/错误价格级）。

    兼容无 symbol 列的单只 bars（测试/部分调用方）；无 symbol 时按全表 shift。
    10%~100% 的跳变（复牌/除权）保留——winsorize + 标签防护处理。
    """
    if df is None or df.empty or "close" not in df.columns:
        return df
    has_sym = "symbol" in df.columns
    out = df.copy()
    if has_sym:
        out = out.sort_values(["symbol", "trade_date"])
        prev = out.groupby("symbol")["close"].shift(1)
    else:
        out = out.sort_values("trade_date")
        prev = out["close"].shift(1)
    ret = pd.to_numeric(out["close"], errors="coerce") / prev - 1.0
    bad = ret.abs() > 1.0
    if int(bad.sum()) > 0:
        logger.warning("清洗绝对污染行 %d 条（|日收益|>100%%）", int(bad.sum()))
        out = out[~bad.fillna(False)]
    return out


def update_daily_bars(store: SqliteStore, provider: DataProvider,
                      symbols: list[str], data_version: str,
                      lookback_days: int = 1830, workers: int = 8) -> int:
    """增量补齐日线（线程池并发）。返回更新条数。"""
    from aiq.common.timezone import now as tz_now
    from aiq.common.calendar import is_trade_date
    today = tz_now().strftime("%Y-%m-%d")
    # 用最近交易日作为"目标最新日"：周末/节假日不更新当日（audit HIGH bug：
    # 原用 wall-clock today，周末会把周五已是最新的股票误判为需更新）
    end = today if is_trade_date(today) else _prev_trade_date(today)
    default_start = (tz_now() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")

    def _one(sym: str) -> int:
        try:
            rows = store.query(
                "SELECT MIN(trade_date) AS mn, MAX(trade_date) AS mx FROM daily_bar "
                "WHERE symbol=? AND data_version=?",
                (sym, data_version))
            mn = rows[0]["mn"] if rows and rows[0]["mn"] else ""
            mx = rows[0]["mx"] if rows and rows[0]["mx"] else ""
            if mx and mx >= end:
                return 0  # 已是最新
            # 已有完整历史 → 只增量拉缺的窗口；否则从 default_start 回填
            start = mx if (mn and mn <= default_start) else default_start
            df = provider.daily_hist(sym, start, end)
            if df is None or df.empty:
                return 0
            # P（2026-08-07 HuntDataExec）：真实 source 透传——provider 各降级
            # 分支在 df.attrs 标记；upsert 的"不同源不覆盖"防护据此生效
            # （sina_raw 不复权数据只补缺失窗口，不覆盖前复权行）
            source = str(df.attrs.get("source", "eastmoney")) if hasattr(df, "attrs") else "eastmoney"
            store.upsert_bars(_normalize_bars(df).to_dict("records"), data_version,
                              source=source)
            return len(df)
        except Exception as e:  # noqa: BLE001
            logger.warning("日线更新失败 %s: %s", sym, e)
            return 0

    from concurrent.futures import ThreadPoolExecutor, as_completed
    total = 0
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_one, sym): sym for sym in symbols}
        for fut in as_completed(futures):
            total += fut.result()
            done += 1
            if done % 200 == 0:
                logger.info("日线更新进度 %d/%d", done, len(symbols))
    logger.info("日线更新完成: %d 只 / %d 条", len(symbols), total)
    return total


def update_fundamentals(store: SqliteStore, provider: DataProvider,
                        symbols: list[str], data_version: str) -> int:
    """财务指标 → fundamental 表（按公告日/报告期对齐）。"""
    total = 0
    for sym in symbols:
        try:
            df = provider.financial_indicators(sym)
            if df is None or df.empty:
                continue
            # 找到报告期列与关键指标列（akshare 返回中文字段）
            cols = {str(c).strip(): c for c in df.columns}
            report_col = cols.get("报告期") or cols.get("日期")
            if report_col is None:
                continue
            rows = []
            for _, r in df.iterrows():
                report = str(r[report_col])[:10]
                # 公告日：优先"公告日期"列，否则保守取报告期末 + 4 个月
                if "公告日期" in cols and pd.notna(r[cols["公告日期"]]):
                    announce = str(r[cols["公告日期"]])[:10]
                else:
                    announce = (pd.Timestamp(report) + pd.DateOffset(months=4)).strftime("%Y-%m-%d")
                def num(key: str) -> float | None:
                    c = cols.get(key)
                    if c is None or pd.isna(r[c]):
                        return None
                    try:
                        return float(r[c])
                    except (TypeError, ValueError):
                        return None
                rows.append({
                    "symbol": sym, "announce_date": announce, "report_date": report,
                    "pe": num("市盈率(动)"), "pb": num("市净率"), "roe": num("净资产收益率(%)"),
                    "net_profit_yoy": num("净利润增长率(%)"),
                    "revenue_yoy": num("主营业务收入增长率(%)"),
                    "dividend_yield": None, "market_cap": None, "total_cap": None,
                })
            if rows:
                store.executemany(
                    "INSERT OR REPLACE INTO fundamental(symbol, announce_date, report_date, pe, pb, "
                    "roe, net_profit_yoy, revenue_yoy, dividend_yield, market_cap, total_cap, data_version) "
                    "VALUES(:symbol,:announce_date,:report_date,:pe,:pb,:roe,:net_profit_yoy,"
                    ":revenue_yoy,:dividend_yield,:market_cap,:total_cap,:data_version)",
                    [{**r, "data_version": data_version} for r in rows])
                total += len(rows)
        except Exception as e:  # noqa: BLE001
            logger.warning("财务更新失败 %s: %s", sym, e)
    return total


def update_fundamentals_baostock(store: SqliteStore, symbols: list[str],
                                 data_version: str, workers: int = 8,
                                 years: int = 3) -> int:
    """baostock 季度财报（按公告日对齐）写入 fundamental 表。"""
    from aiq.data.baostock_client import fetch_profit_growth
    total = 0

    def _one(sym: str) -> int:
        try:
            df = fetch_profit_growth(sym, years=years)
            if df is None or df.empty:
                return 0
            rows = []
            for _, r in df.iterrows():
                def num(key: str) -> float | None:
                    v = r.get(key)
                    if v in (None, "", "nan", "NaN") or pd.isna(v):
                        return None
                    try:
                        return float(v)
                    except (TypeError, ValueError):
                        return None
                rows.append({
                    "symbol": sym, "announce_date": str(r["announce_date"])[:10],
                    "report_date": str(r.get("report_date", ""))[:10],
                    "roe": num("roeAvg"), "net_profit_yoy": num("YOYNI"),
                    "revenue_yoy": None, "pe": None, "pb": None,
                    "market_cap": None, "total_cap": None, "dividend_yield": None,
                    "data_version": data_version,
                })
            if rows:
                store.executemany(
                    "INSERT OR REPLACE INTO fundamental(symbol, announce_date, report_date, pe, pb, "
                    "roe, net_profit_yoy, revenue_yoy, dividend_yield, market_cap, total_cap, "
                    "data_version) VALUES(:symbol,:announce_date,:report_date,:pe,:pb,:roe,"
                    ":net_profit_yoy,:revenue_yoy,:dividend_yield,:market_cap,:total_cap,:data_version)",
                    rows)
                return len(rows)
        except Exception as e:  # noqa: BLE001
            logger.warning("baostock 财务失败 %s: %s", sym, e)
        return 0

    from concurrent.futures import ThreadPoolExecutor, as_completed
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_one, sym): sym for sym in symbols}
        for fut in as_completed(futures):
            total += fut.result()
            done += 1
            if done % 200 == 0:
                logger.info("财务更新进度 %d/%d", done, len(symbols))
    logger.info("baostock 财务更新完成: %d 条", total)
    return total


def update_fundamentals_sina(store: SqliteStore, symbols: list[str],
                             data_version: str, workers: int = 8) -> int:
    """新浪财务摘要（ak.stock_financial_abstract）→ fundamental 表。

    公告日 = 报告期末 + 保守滞后（年报 +4 个月，季报 +2 个月），确保不泄露未来
    数据（披露截止日分别为 4/30、4/30、8/31、10/31）。
    """
    import akshare as ak
    from aiq.common.timezone import now as tz_now
    import numpy as np

    valuation = _fetch_realtime_valuation()
    if valuation:
        covered = sum(1 for s in symbols if valuation.get(s))
        logger.info("实时估值快照: %d/%d 只可填充 pe/pb/市值", covered, len(symbols))

    def _num(v) -> float | None:
        if v is None or pd.isna(v):
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    def _one(sym: str) -> int:
        try:
            df = ak.stock_financial_abstract(symbol=sym)
            if df is None or df.empty or "指标" not in df.columns:
                return 0
            inds = df["指标"].astype(str)
            idx = {}
            for name, key in (("roe", "净资产收益率(ROE)"), ("revenue_yoy", "营业总收入增长率"),
                              ("net_profit_yoy", "归母净利润增长率"), ("eps", "基本每股收益")):
                m = inds[inds == key]
                if not m.empty:
                    idx[name] = m.index[0]
            if not idx:
                return 0
            period_cols = [c for c in df.columns if c != "指标" and str(c).isdigit()]
            rows = []
            for col in period_cols:
                period = pd.Timestamp(str(col))
                # 保守公告日：年报 +4 个月，其余 +2 个月
                lag = pd.DateOffset(months=4) if period.month == 12 else pd.DateOffset(months=2)
                announce = (period + lag).strftime("%Y-%m-%d")
                row = {"symbol": sym, "announce_date": announce,
                       "report_date": period.strftime("%Y-%m-%d"),
                       "roe": _num(df.loc[idx["roe"], col]) if "roe" in idx else None,
                       "net_profit_yoy": _num(df.loc[idx["net_profit_yoy"], col]) if "net_profit_yoy" in idx else None,
                       "revenue_yoy": _num(df.loc[idx["revenue_yoy"], col]) if "revenue_yoy" in idx else None,
                       "pe": None, "pb": None, "market_cap": None, "total_cap": None,
                       "turnover_rate": None, "dividend_yield": None, "data_version": data_version}
                rows.append(row)
            # P（2026-08-07 HuntDataExec 修复）：实时估值不再填"最新报告期"行——
            # 旧实现逐日 REPLACE 改写 announce_date=报告期+lag（过去日期）的行内容，
            # 历史 as-of 查询可见 8 月 7 日的估值 → 回测/回放未来函数泄漏。
            # 估值改为独立行：report_date=announce_date=写入日——历史 as-of（当天
            # 之前）不可见，实盘当日 as-of 可见；同日重复运行 REPLACE 幂等。
            val = valuation.get(sym)
            if val and (val.get("pe") is not None or val.get("pb") is not None
                        or val.get("market_cap") is not None):
                _today = tz_now().strftime("%Y-%m-%d")
                rows.append({"symbol": sym, "announce_date": _today,
                             "report_date": _today,
                             "roe": None, "net_profit_yoy": None,
                             "revenue_yoy": None,
                             "pe": val.get("pe"), "pb": val.get("pb"),
                             "market_cap": val.get("market_cap"),
                             "total_cap": val.get("total_cap"),
                             "turnover_rate": val.get("turnover_rate"),
                             "dividend_yield": None,
                             "data_version": data_version})
            if rows:
                store.executemany(
                    "INSERT OR REPLACE INTO fundamental(symbol, announce_date, report_date, pe, pb, "
                    "roe, net_profit_yoy, revenue_yoy, dividend_yield, market_cap, total_cap, "
                    "turnover_rate, data_version) VALUES(:symbol,:announce_date,:report_date,:pe,:pb,:roe,"
                    ":net_profit_yoy,:revenue_yoy,:dividend_yield,:market_cap,:total_cap,:turnover_rate,:data_version)",
                    rows)
                return len(rows)
        except Exception as e:  # noqa: BLE001
            logger.warning("新浪财务失败 %s: %s", sym, e)
        return 0

    from concurrent.futures import ThreadPoolExecutor, as_completed
    total, done = 0, 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_one, sym): sym for sym in symbols}
        for fut in as_completed(futures):
            total += fut.result()
            done += 1
            if done % 300 == 0:
                logger.info("财务更新进度 %d/%d", done, len(symbols))
    logger.info("新浪财务更新完成: %d 条", total)
    return total


def update_sentiment_data(store: SqliteStore, date: str | None = None) -> int:
    """盘后增量：资金流即时 + 涨停板池 + 近 5 日龙虎榜。

    资金流/涨停池只有"当日即时"快照（历史接口被东财封锁），每日收盘累计；
    龙虎榜支持区间查询，回补近 5 个自然日（含周末，防止停牌/节假漏数据）。
    date 缺省为今天；传历史日期时回填该日涨停池与龙虎榜（资金流仅即时，
    历史不可用，P1-10 回填脚本按日调用）。返回写入总条数。
    """
    from aiq.data.sentiment_sources import (fetch_fund_flow, fetch_lhb,
                                            fetch_limit_up_pool)
    from aiq.common.timezone import now as tz_now

    today = date or tz_now().strftime("%Y-%m-%d")
    total = 0

    # 1) 资金流即时（仅当日增量抓取；历史回填时跳过）
    if date is None:
        try:
            ff = fetch_fund_flow()
            if not ff.empty:
                rows = [{"trade_date": today, **r} for r in ff.to_dict("records")]
                store.executemany(
                    "INSERT OR REPLACE INTO fund_flow_daily(trade_date, symbol, main_net, "
                    "super_large_net, large_net, change_pct, turnover_rate, amount) "
                    "VALUES(:trade_date,:symbol,:main_net,:super_large_net,:large_net,"
                    ":change_pct,:turnover_rate,:amount)", rows)
                total += len(rows)
                logger.info("资金流即时更新 %d 条 (%s)", len(rows), today)
        except Exception as e:  # noqa: BLE001
            logger.warning("资金流更新失败: %s", e)

    # 2) 涨停板池
    try:
        zt = fetch_limit_up_pool(date=today.replace("-", ""))
        if not zt.empty:
            rows = [{"trade_date": today, **r} for r in zt.to_dict("records")]
            store.executemany(
                "INSERT OR REPLACE INTO limit_up_pool(trade_date, symbol, change_pct, "
                "latest_price, turnover_rate, first_limit_time, last_limit_time, "
                "open_times, limit_stat, flow_amt, is_zt) "
                "VALUES(:trade_date,:symbol,:change_pct,:latest_price,:turnover_rate,"
                ":first_limit_time,:last_limit_time,:open_times,:limit_stat,:flow_amt,:is_zt)",
                rows)
            total += len(rows)
            logger.info("涨停板池更新 %d 条 (%s)", len(rows), today)
    except Exception as e:  # noqa: BLE001
        logger.warning("涨停板池更新失败: %s", e)

    # 3) 龙虎榜（近 5 日回补，含周末；历史回填时以目标日为中心）
    try:
        from datetime import timedelta
        if date is None:
            start = (tz_now() - timedelta(days=7)).strftime("%Y%m%d")
            end = tz_now().strftime("%Y%m%d")
        else:
            start = (pd.Timestamp(date) - timedelta(days=3)).strftime("%Y%m%d")
            end = (pd.Timestamp(date) + timedelta(days=3)).strftime("%Y%m%d")
        lhb = fetch_lhb(start, end)
        if not lhb.empty:
            rows = lhb.to_dict("records")
            store.executemany(
                "INSERT OR REPLACE INTO lhb_record(trade_date, symbol, name, change_pct, "
                "close_price, net_buy, buy_amt, sell_amt) "
                "VALUES(:trade_date,:symbol,:name,:change_pct,:close_price,"
                ":net_buy,:buy_amt,:sell_amt)", rows)
            total += len(rows)
            logger.info("龙虎榜更新 %d 条 (%s ~ %s)", len(rows), start, end)
    except Exception as e:  # noqa: BLE001
        logger.warning("龙虎榜更新失败: %s", e)

    return total


def update_instruments(store: SqliteStore, snapshot: pd.DataFrame) -> int:
    """由快照维护 instrument 表（名称/板块/状态）。"""
    if snapshot is None or snapshot.empty:
        return 0
    rows = []
    for _, r in snapshot.iterrows():
        sym = str(r.get("symbol", "")).zfill(6)
        if not sym:
            continue
        name = str(r.get("name", ""))
        is_st = 1 if ("ST" in name or "退" in name) else 0
        rows.append((sym, name, sym[:3], None, None, is_st, "active"))
    if rows:
        # P（2026-08-04 审计 DL#4）：UPSERT 只更新可变字段——旧实现 INSERT OR
        # REPLACE 全行覆盖，list_date/delist_date 每次被清成 NULL（库内 5533 行
        # 全 NULL，上市日期信息永久丢失）。
        store.executemany(
            "INSERT INTO instrument(symbol, name, board, is_st, status) VALUES(?,?,?,?,?) "
            "ON CONFLICT(symbol) DO UPDATE SET name=excluded.name, board=excluded.board, "
            "is_st=excluded.is_st, status=excluded.status",
            [(r[0], r[1], r[2], r[5], r[6]) for r in rows])
    return len(rows)
