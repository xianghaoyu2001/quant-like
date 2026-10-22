"""Point-in-time 数据视图 —— 全项目防未来函数的总闸门。

任何模块（特征、训练、回测、RL、LLM 新闻）取数据都必须通过本视图，
禁止直接查询全量表。视图保证：T 时刻的决策只能看到 <= T 的数据。
"""

from __future__ import annotations

from datetime import datetime, time
from typing import Sequence

import pandas as pd

from aiq.common.timezone import to_tz
from aiq.data.sqlite_store import SqliteStore

MARKET_CLOSE = time(15, 0)


class PointInTimeView:
    def __init__(self, store: SqliteStore, up_to: datetime, data_version: str,
                 intraday_snapshot: pd.DataFrame | None = None):
        self.store = store
        self.up_to = to_tz(up_to)
        self.data_version = data_version
        # 盘中快照（可选，仅实盘使用；回测中为 None）
        self._intraday_snapshot = intraday_snapshot

    # ------------------------------------------------------------------
    def _bars_cutoff_date(self) -> str:
        """日线可用截止日：盘中不含当日（当日 bar 未完成），收盘后含当日。"""
        if self.up_to.time() < MARKET_CLOSE:
            # 盘中：trade_date 严格小于今日
            return self.up_to.date().isoformat(), True   # (cutoff, exclusive)
        return self.up_to.date().isoformat(), False      # 收盘后：含今日

    def bars(self, symbol: str) -> pd.DataFrame:
        """该股票截至 up_to 的日线（不含未来）。"""
        cutoff, exclusive = self._bars_cutoff_date()
        rows = self.store.load_bars(symbol, self.data_version, end=None)
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        if exclusive:
            df = df[df["trade_date"] < cutoff]
        else:
            df = df[df["trade_date"] <= cutoff]
        return df.sort_values("trade_date").reset_index(drop=True)

    def bars_many(self, symbols: Sequence[str]) -> pd.DataFrame:
        frames = [self.bars(s) for s in symbols]
        frames = [f for f in frames if not f.empty]
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def bars_bulk_map(self, symbols: Sequence[str],
                      lookback_days: int = 600) -> dict[str, pd.DataFrame]:
        """批量加载并应用 as-of 过滤，返回 {symbol: as-of bars DataFrame}。

        compute_features 用它一次 SQL 取全池日线，消除逐股查询的 IO 瓶颈。

        lookback_days：只取截止日前 N 个自然日（默认 600 ≈ 400 交易日）。
        P（2026-09-16 周期 OOM 根治）：原实现不传 start → `load_bars_many` 拉取
        **全部历史**（实测 5535 只 × 1377 行 ≈ 760 万行）并以 list[dict] 驻留
        （约 6-8GB 峰值）。16GB 机器上前台程序占用偏多时，周期特征阶段即
        MemoryError → 周期 error → 巡检每分钟告警轰炸（用户实证）。
        特征最长窗口为 f_dist_high_250（250 交易日）+ 前置丢弃 ~60 行 ≈ 310
        交易日；600 自然日（≈400 交易日）留足余量，同时把加载量降到约 1/3。
        三个调用方（compute_features / 趋势过滤 / 持仓 bars）均只需近期历史。
        """
        cutoff, exclusive = self._bars_cutoff_date()
        start = (pd.Timestamp(cutoff) - pd.Timedelta(days=lookback_days)) \
            .strftime("%Y-%m-%d")
        raw = self.store.load_bars_many(symbols, self.data_version, start=start)
        out: dict[str, pd.DataFrame] = {}
        for sym, rows in raw.items():
            if not rows:
                continue
            df = pd.DataFrame(rows)
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            if exclusive:
                df = df[df["trade_date"] < cutoff]
            else:
                df = df[df["trade_date"] <= cutoff]
            if df.empty:
                continue
            out[sym] = df.sort_values("trade_date").reset_index(drop=True)
        return out

    def fundamentals_bulk_map(self, symbols: Sequence[str]) -> dict[str, pd.DataFrame]:
        """批量加载并应用公告日 as-of 过滤，返回 {symbol: DataFrame}。"""
        cutoff = self.up_to.date().isoformat()
        raw = self.store.load_fundamentals_many(symbols, self.data_version)
        out: dict[str, pd.DataFrame] = {}
        for sym, rows in raw.items():
            if not rows:
                continue
            df = pd.DataFrame(rows)
            df = df[df["announce_date"].astype(str) <= cutoff]
            if not df.empty:
                out[sym] = df.sort_values("announce_date")
        return out

    def latest_close(self, symbol: str) -> float | None:
        df = self.bars(symbol)
        if df.empty:
            return None
        return float(df.iloc[-1]["close"])

    def news(self, symbols: Sequence[str] | None = None) -> pd.DataFrame:
        """发布时间 <= up_to 的新闻。"""
        up_to_iso = self.up_to.isoformat()
        rows = self.store.load_news(symbols, up_to=up_to_iso)
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        df["publish_time"] = pd.to_datetime(df["publish_time"], format="mixed")
        return df

    def fundamentals(self, symbol: str) -> pd.DataFrame:
        """公告日 <= up_to 的基本面数据（按公告日，不用报告期）。"""
        cutoff = self.up_to.date().isoformat()
        rows = self.store.query(
            "SELECT * FROM fundamental WHERE symbol=? AND data_version=? AND announce_date<=? "
            "ORDER BY announce_date",
            (symbol, self.data_version, cutoff))
        return pd.DataFrame(rows)

    def snapshot(self) -> pd.DataFrame:
        """盘中快照（<= up_to）；回测中为空 DataFrame。"""
        if self._intraday_snapshot is None or self._intraday_snapshot.empty:
            return pd.DataFrame()
        return self._intraday_snapshot

    def market_index(self, symbol: str) -> pd.DataFrame:
        return self.bars(symbol)
