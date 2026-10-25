"""事件数据（P2-4.6）：业绩预告 / 解禁 / 减持。

A 股 alpha 的重要来源，也是 LLM 智能体最缺的上下文。数据源为 akshare
东财接口（与主数据源同网络依赖：校园网封锁时自动跳过，恢复后自动生效）。
写入独立表，全部抓取容错（失败不阻塞主流程）；特征管线按公告日 as-of 附加。
"""

from __future__ import annotations

import logging

import pandas as pd

from aiq.data.sqlite_store import SqliteStore

logger = logging.getLogger(__name__)

_SCHEMA_EXTRA = """
CREATE TABLE IF NOT EXISTS forecast_event(
    symbol TEXT NOT NULL, announce_date TEXT NOT NULL, report_date TEXT,
    forecast_type TEXT, net_profit_min REAL, net_profit_max REAL,
    change_pct_min REAL, change_pct_max REAL, summary TEXT,
    PRIMARY KEY(symbol, announce_date, report_date)
);
CREATE TABLE IF NOT EXISTS unlock_event(
    symbol TEXT NOT NULL, unlock_date TEXT NOT NULL,
    shares REAL, ratio REAL, market_value REAL,
    PRIMARY KEY(symbol, unlock_date)
);
CREATE TABLE IF NOT EXISTS reduce_event(
    symbol TEXT NOT NULL, announce_date TEXT NOT NULL,
    holder TEXT, shares REAL, ratio REAL, price REAL,
    PRIMARY KEY(symbol, announce_date, holder)
);
"""


def ensure_schema(store: SqliteStore) -> None:
    """建事件表（幂等；逐条执行，sqlite3 execute 不支持多语句）。"""
    for stmt in _SCHEMA_EXTRA.split(";"):
        s = stmt.strip()
        if not s:
            continue
        try:
            store.execute(s)
        except Exception as e:  # noqa: BLE001
            logger.warning("事件表建表失败: %s", e)


def _recent_report_periods(n: int = 4) -> list[str]:
    """最近 n 个季度末（YYYYMMDD），供业绩预告接口轮询。"""
    from datetime import date as _date
    out: list[str] = []
    y, m = _date.today().year, _date.today().month
    for _ in range(n):
        qm = ((m - 1) // 3) * 3 + 1  # 季度首月：1/4/7/10
        yq, mq = (y - 1, 10) if qm == 1 else (y, qm)
        em = {1: "0331", 4: "0630", 7: "0930", 10: "1231"}[mq]
        out.append(f"{yq}{em}")
        y, m = yq, mq - 3 if mq > 3 else mq + 9
    return out


def fetch_forecast(store: SqliteStore, symbols: list[str]) -> int:
    """业绩预告（东财，akshare）。返回写入条数。

    P：接口为全市场批量接口，原实现在每只股票循环内调用（5000 次重复抓取）
    且报告期硬编码；改为循环外按最近季度末轮询一次，再按代码过滤。
    """
    try:
        import akshare as ak
    except Exception as e:  # noqa: BLE001
        logger.warning("akshare 不可用，跳过业绩预告: %s", e)
        return 0
    # 全市场最新业绩预告表（轮询最近季度末，取第一个非空）
    df = None
    for period in _recent_report_periods():
        try:
            df = ak.stock_yjyg_em(date=period)
            if df is not None and not df.empty:
                logger.info("业绩预告报告期 %s 数据 %d 行", period, len(df))
                break
        except Exception as e:  # noqa: BLE001
            logger.debug("业绩预告报告期 %s 抓取失败: %s", period, e)
    if df is None or df.empty or "股票代码" not in df.columns:
        logger.warning("业绩预告全市场表不可用（各报告期均失败）")
        return 0
    df = df[df["股票代码"].astype(str).str.zfill(6).isin(symbols)]
    n = 0
    for _, r in df.iterrows():
        store.execute(
            "INSERT OR REPLACE INTO forecast_event(symbol, announce_date, "
            "report_date, forecast_type, net_profit_min, net_profit_max, "
            "change_pct_min, change_pct_max, summary) VALUES(?,?,?,?,?,?,?,?,?)",
            (str(r.get("股票代码", "")).zfill(6), str(r.get("公告日期", ""))[:10],
             str(r.get("报告期", ""))[:10], r.get("预测指标", ""), _num(r.get("业绩变动下限")),
             _num(r.get("业绩变动上限")), _num(r.get("业绩变动幅度下限")),
             _num(r.get("业绩变动幅度上限")), str(r.get("业绩变动摘要", ""))[:300]))
        n += 1
    logger.info("业绩预告写入 %d 条", n)
    return n


def fetch_unlock(store: SqliteStore, symbols: list[str]) -> int:
    """限售解禁（akshare 东财）。"""
    try:
        import akshare as ak
    except Exception as e:  # noqa: BLE001
        logger.warning("akshare 不可用，跳过解禁: %s", e)
        return 0
    n = 0
    for sym in symbols:
        try:
            df = ak.stock_restricted_release_queue_em(symbol=sym)
            if df is None or df.empty:
                continue
            for _, r in df.iterrows():
                store.execute(
                    "INSERT OR REPLACE INTO unlock_event(symbol, unlock_date, "
                    "shares, ratio, market_value) VALUES(?,?,?,?,?)",
                    (sym, str(r.get("解禁时间", ""))[:10], _num(r.get("解禁数量")),
                     _num(r.get("解禁股数占总股本比例")), _num(r.get("解禁股数占流通股比例"))))
                n += 1
        except Exception as e:  # noqa: BLE001
            logger.debug("解禁抓取失败 %s: %s", sym, e)
    return n


def fetch_reduce(store: SqliteStore, symbols: list[str]) -> int:
    """股东减持（akshare 东财）。"""
    try:
        import akshare as ak
    except Exception as e:  # noqa: BLE001
        logger.warning("akshare 不可用，跳过减持: %s", e)
        return 0
    n = 0
    for sym in symbols:
        try:
            df = ak.stock_share_hold_change_cninfo(symbol=sym)
            if df is None or df.empty:
                continue
            for _, r in df.iterrows():
                store.execute(
                    "INSERT OR REPLACE INTO reduce_event(symbol, announce_date, "
                    "holder, shares, ratio, price) VALUES(?,?,?,?,?,?)",
                    (sym, str(r.get("变动日期", ""))[:10],
                     str(r.get("股东名称", ""))[:80], _num(r.get("变动数量")),
                     _num(r.get("变动比例")), _num(r.get("成交均价"))))
                n += 1
        except Exception as e:  # noqa: BLE001
            logger.debug("减持抓取失败 %s: %s", sym, e)
    return n


def update_events(store: SqliteStore, symbols: list[str]) -> dict[str, int]:
    """全量更新（容错；各事件独立失败不影响其他）。"""
    ensure_schema(store)
    out = {}
    try:
        out["forecast"] = fetch_forecast(store, symbols)
    except Exception as e:  # noqa: BLE001
        logger.warning("业绩预告更新失败: %s", e)
    try:
        out["unlock"] = fetch_unlock(store, symbols)
    except Exception as e:  # noqa: BLE001
        logger.warning("解禁更新失败: %s", e)
    try:
        out["reduce"] = fetch_reduce(store, symbols)
    except Exception as e:  # noqa: BLE001
        logger.warning("减持更新失败: %s", e)
    logger.info("事件数据更新: %s", out)
    return out


def load_events_asof(store: SqliteStore, date: str,
                     symbols: list[str] | None = None) -> dict[str, dict]:
    """as-of 事件视图：{symbol: {forecast_change_pct, unlock_days_away,
    reduce_ratio}}——供特征/LLM 上下文使用（P2-4.6）。"""
    try:
        ensure_schema(store)  # 旧库无事件表时先建（幂等）
    except Exception:  # noqa: BLE001
        pass
    out: dict[str, dict] = {}
    try:
        sym_clause = ""
        params: list = [date]
        if symbols:
            ph = ",".join("?" * len(symbols))
            sym_clause = f" AND symbol IN ({ph})"
            params = [date, *symbols]
        fc = store.query(
            f"SELECT symbol, change_pct_max, change_pct_min FROM forecast_event "
            f"WHERE announce_date<=?{sym_clause} "
            f"ORDER BY announce_date DESC", params)
        # P2-1（2026-10-25 审查）：as-of 语义是"取**最近一次**已公告的预告"。
        # 旧实现按 announce_date DESC 取行后**逐行无条件赋值** → 最后一次赋值
        # 来自**最旧**的一行，等于整个 as-of 取反。当前每 symbol 仅 1 行故未显形，
        # 表积累后会静默出错。改为"已有值就不再覆盖"（DESC 下第一行即最新）。
        for r in fc:
            d = out.setdefault(r["symbol"], {})
            if d.get("f_forecast_change_pct") is not None:
                continue
            mx, mn = r["change_pct_max"], r["change_pct_min"]
            if mx is not None or mn is not None:
                d["f_forecast_change_pct"] = (float(mx or 0) + float(mn or 0)) / 2
        uk = store.query(
            f"SELECT symbol, unlock_date, market_value FROM unlock_event "
            f"WHERE unlock_date>=?{sym_clause} ORDER BY unlock_date", [date, *symbols] if symbols else [date])
        for r in uk:
            d = out.setdefault(r["symbol"], {})
            d.setdefault("f_unlock_days_away", None)
            if r["unlock_date"]:
                from datetime import datetime
                try:
                    days = (datetime.strptime(str(r["unlock_date"])[:10], "%Y-%m-%d").date()
                            - datetime.strptime(str(date)[:10], "%Y-%m-%d").date()).days
                    if d["f_unlock_days_away"] is None or days < d["f_unlock_days_away"]:
                        d["f_unlock_days_away"] = float(days)
                except ValueError:
                    pass
        rd = store.query(
            f"SELECT symbol, ratio FROM reduce_event WHERE announce_date<=?{sym_clause}",
            [date, *symbols] if symbols else [date])
        for r in rd:
            d = out.setdefault(r["symbol"], {})
            d.setdefault("f_reduce_ratio", 0.0)
            if r["ratio"] is not None:
                d["f_reduce_ratio"] = float(d.get("f_reduce_ratio", 0.0)) + float(r["ratio"])
    except Exception as e:  # noqa: BLE001
        logger.warning("事件 as-of 视图读取失败: %s", e)
    return out


def _num(v) -> float | None:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
