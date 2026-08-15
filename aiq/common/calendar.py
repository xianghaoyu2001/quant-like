"""A 股交易日历（新浪来源 + 本地缓存，缓存超 7 天自动刷新，P2-7）。"""

from __future__ import annotations

import json
import logging
import time
from datetime import date
from pathlib import Path

import pandas as pd

from aiq.config import load_config
from aiq.data.akshare_client import AkshareClient

logger = logging.getLogger(__name__)

_CACHE = None
_CACHE_MTIME = None
_CACHE_MAX_AGE_DAYS = 7


def _cache_path() -> Path:
    cfg = load_config()
    return Path(cfg["paths"]["data_dir"]) / "trade_calendar.json"


def _load_or_fetch() -> list[str]:
    global _CACHE, _CACHE_MTIME
    path = _cache_path()
    mtime = path.stat().st_mtime if path.exists() else 0.0
    if _CACHE is not None and mtime == _CACHE_MTIME:
        return _CACHE
    dates: list[str] | None = None
    if path.exists():
        try:
            dates = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
    # 缓存缺失或超 7 天未刷新（节假日变更/新年数据）→ 尝试重新抓取，失败回退旧缓存
    if not path.exists() or (time.time() - mtime > _CACHE_MAX_AGE_DAYS * 86400):
        try:
            client = AkshareClient()
            fresh = client.get_trade_calendar()
            if fresh:
                dates = fresh
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(fresh), encoding="utf-8")
                mtime = path.stat().st_mtime
        except Exception:  # noqa: BLE001
            pass
    _CACHE = dates or []
    _CACHE_MTIME = mtime
    return _CACHE


def is_trade_date(d: date | str) -> bool:
    ds = d.isoformat() if isinstance(d, date) else str(d)
    dates = _load_or_fetch()
    if not dates:
        # P（2026-08-07 HuntSignals）：缓存缺失/损坏时返回空集 → 全系统误判
        # 非交易日停摆（调度作业全跳、仅记"非交易日"误导日志）。回退工作日
        # 近似 + 告警——宁可周末多跑一次空抓取，不能静默停摆数天。
        logger.warning("交易日历为空（缓存缺失/损坏或抓取失败），回退工作日近似")
        try:
            return pd.Timestamp(ds).weekday() < 5
        except Exception:  # noqa: BLE001
            return True
    return ds in dates


def next_trade_date(d: date | str, max_days: int = 30) -> date:
    from datetime import timedelta

    ds = date.fromisoformat(d) if isinstance(d, str) else d
    dates = {x for x in _load_or_fetch()}
    for _ in range(1, max_days + 1):
        ds += timedelta(days=1)
        if ds.isoformat() in dates:
            return ds
    raise RuntimeError(f"{max_days} 天内找不到下一交易日，请更新交易日历")


def count_trade_days(start: date | str, end: date | str) -> int | None:
    """[start, end] 区间交易日数（含两端）。日历不可用时返回 None（调用方回退近似）。"""
    s = date.fromisoformat(start) if isinstance(start, str) else start
    e = date.fromisoformat(end) if isinstance(end, str) else end
    try:
        dates = {x for x in _load_or_fetch()}
        if not dates:
            return None
        return sum(1 for x in dates if s.isoformat() <= x <= e.isoformat())
    except Exception:  # noqa: BLE001
        return None
