"""A 股交易日历（新浪来源 + 本地缓存，缓存超 7 天自动刷新，P2-7）。"""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path

from aiq.config import load_config
from aiq.data.akshare_client import AkshareClient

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
    return ds in _load_or_fetch()


def next_trade_date(d: date | str, max_days: int = 30) -> date:
    from datetime import timedelta

    ds = date.fromisoformat(d) if isinstance(d, str) else d
    dates = {x for x in _load_or_fetch()}
    for _ in range(1, max_days + 1):
        ds += timedelta(days=1)
        if ds.isoformat() in dates:
            return ds
    raise RuntimeError(f"{max_days} 天内找不到下一交易日，请更新交易日历")
