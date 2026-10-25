"""P0 回归（2026-08-16）：决策链历史查询的 as-of 上界。

回放 build_decision_chain(now=历史日期) 时，卖出冷却与利空硬过滤两条查询
必须带决策时刻上界——否则未来的实盘卖出记录/公告会泄漏进历史决策
（replay 回测未来函数：未来的卖出冷却误杀历史买入、未来的立案调查公告
否决历史买入）。
"""

from __future__ import annotations

from aiq.signals.decision import build_decision_chain

CFG = {
    "signals": {"top_k_recommend": 3, "trend_filter": False},
    "risk_rules": {"event_sell_threshold": -0.4},
}

ML = {"688981": 0.90, "688001": 0.60, "600519": 0.30}


def _seed_sell(store, symbol, ts):
    store.execute(
        "INSERT INTO recommendation(cycle_id, ts, symbol, action) VALUES(?,?,?,?)",
        ("c1", ts, symbol, "sell"))


def _seed_news(store, symbol, publish_time, title):
    store.upsert_news([{"symbol": symbol, "title": title, "content": "",
                        "publish_time": publish_time, "source": "test",
                        "url": f"u_{symbol}_{publish_time}"}])


def _run(store, now, news_scores=None):
    recs, _regime = build_decision_chain(
        CFG, ML, None, news_scores, None, holdings=set(),
        store=store, now=now)
    return {r["symbol"]: r["action"] for r in recs}


def test_cooldown_ignores_future_sells(store):
    """决策日之后的实盘卖出不得冷却历史买入（未来函数）。"""
    _seed_sell(store, "688981", "2026-08-01T10:00:00")
    acts = _run(store, "2026-03-05")
    assert acts["688981"] == "buy"


def test_cooldown_blocks_recent_sells(store):
    _seed_sell(store, "688981", "2026-03-04T14:00:00")   # 回放日前一日卖出
    acts = _run(store, "2026-03-05")
    assert acts["688981"] == "hold"


def test_hard_bad_news_ignores_future_news(store):
    """决策日之后发布的立案调查公告不得否决历史买入（未来函数）。"""
    _seed_news(store, "688981", "2026-06-01T09:00:00", "某公司被立案调查")
    # 用另一只票的坏情绪激活硬过滤分支；被测票只可能经标题查询命中
    acts = _run(store, "2026-03-05", news_scores={"688001": -0.5})
    assert acts["688001"] == "hold"
    assert acts["688981"] == "buy"


def test_hard_bad_news_blocks_same_day_news(store):
    _seed_news(store, "688981", "2026-03-05T08:00:00", "某公司被立案调查")
    acts = _run(store, "2026-03-05", news_scores={"688001": -0.5})
    assert acts["688981"] == "hold"


def test_hard_bad_news_works_without_llm_scores(store):
    """P0-3 回归锁：**关键词硬过滤不得依赖 LLM 情绪分**。

    `llm.enabled=false` 期间 `news_scores` 恒为空。旧实现把关键词查询整段嵌在
    `if _bad_news:` 里，而 `_bad_news` 只由情绪分产生 → 立案调查/退市风险等
    硬利空 26 天零拦截（叠加"新闻表也不再更新"构成双重失效）。
    这里传空 news_scores 复现"LLM 关闭"场景，硬过滤仍必须生效。
    """
    _seed_news(store, "688981", "2026-03-05T08:00:00", "某公司被立案调查")
    acts = _run(store, "2026-03-05", news_scores={})      # ← LLM 关闭：无情绪分
    assert acts["688981"] == "hold", (
        "LLM 关闭时关键词硬过滤未生效 → P0-3 复发（立案调查类硬利空会被买入）")


def test_hard_bad_news_risky_keywords_blocked(store):
    """退市风险/财务造假等硬关键词同样在无情绪分时生效。"""
    _seed_news(store, "688001", "2026-03-05T08:30:00", "关于公司股票被实施退市风险警示的公告")
    acts = _run(store, "2026-03-05", news_scores={})
    assert acts["688001"] == "hold"


def test_hard_bad_news_covers_overnight_announcements(store):
    """P2-12 回归锁：**隔夜利空公告必须拦**（窗口 48h）。

    A 股立案调查/退市风险公告多发于盘后：昨日 15:05 ~ 今日 00:00 发布的公告，
    旧实现的查询起点是"决策日零点"，完全漏拦。改为 `now - 48h` 后必须命中。
    """
    _seed_news(store, "688981", "2026-03-04T20:00:00", "某公司被立案调查")  # 前一日盘后
    acts = _run(store, "2026-03-05", news_scores={})
    assert acts["688981"] == "hold", (
        "隔夜（前一日盘后）的立案调查公告未被拦截 → P2-12 复发")


def test_hard_bad_news_window_not_infinite(store):
    """窗口放大到 48h 后，两天前的旧公告不应再误杀（避免矫枉过正）。"""
    _seed_news(store, "688981", "2026-03-01T10:00:00", "某公司被立案调查")  # 4 天前
    acts = _run(store, "2026-03-05", news_scores={})
    assert acts["688981"] == "buy"
