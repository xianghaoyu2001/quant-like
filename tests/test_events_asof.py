"""P2-1 回归锁：事件 as-of 必须取**最近一次**已公告的记录。

旧实现按 `announce_date DESC` 取行后逐行无条件赋值 → 最终留下的是**最旧**一行
（as-of 语义取反）。当前每 symbol 仅 1 行故未显形，表积累后必错。
"""

from __future__ import annotations

from aiq.data.events import ensure_schema, load_events_asof


def _seed(store, symbol, ann, mx, mn):
    store.execute(
        "INSERT OR REPLACE INTO forecast_event(symbol, announce_date, report_date, "
        "change_pct_max, change_pct_min) VALUES(?,?,?,?,?)",
        (symbol, ann, ann, mx, mn))


def test_asof_forecast_takes_latest_announcement(store):
    ensure_schema(store)
    _seed(store, "600519", "2026-01-10", 50.0, 30.0)    # 旧公告：中值 40
    _seed(store, "600519", "2026-03-10", 120.0, 80.0)   # 新公告：中值 100
    out = load_events_asof(store, "2026-04-01")
    v = out["600519"]["f_forecast_change_pct"]
    assert abs(v - 100.0) < 1e-6, f"取了旧公告的中值 {v}（应为最新 100.0）——P2-1 复发"


def test_asof_forecast_respects_date_cutoff(store):
    ensure_schema(store)
    _seed(store, "600519", "2026-01-10", 50.0, 30.0)
    _seed(store, "600519", "2026-06-10", 120.0, 80.0)   # 决策日之后发布
    out = load_events_asof(store, "2026-04-01")
    v = out.get("600519", {}).get("f_forecast_change_pct")
    assert abs(v - 40.0) < 1e-6, f"未来公告泄漏进来: {v}"
