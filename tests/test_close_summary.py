"""收盘总结增强测试（P2-8）。"""

from __future__ import annotations

from datetime import timedelta

from aiq.common.timezone import now
from aiq.data.sqlite_store import SqliteStore
from aiq.scheduler import jobs


def _cfg(tmp_path) -> dict:
    return {
        "paths": {"data_dir": str(tmp_path), "db_file": "test.db"},
        "paper": {"account_name": "模拟盘", "initial_capital": 1000000.0},
        "backtest": {"commission_rate": 0.00025, "min_commission": 5.0,
                     "stamp_tax_rate": 0.0005, "transfer_fee_rate": 0.00001,
                     "slippage": 0.001},
    }


def _fake_channel(pushed: list, monkeypatch) -> None:
    class _FakeChannel:
        def __init__(self):
            pass

        def push(self, title, text):
            pushed.append((title, text))
            from aiq.notify.weixin_channel import PushResult
            return PushResult(True, "ok")

    # P（2026-08-11）：统一推送后 WeixinChannel 由 notifier 内部导入
    monkeypatch.setattr("aiq.notify.weixin_channel.WeixinChannel", _FakeChannel)


def test_close_summary_enhanced(tmp_path, monkeypatch):
    """收盘总结包含今日盈亏/累计收益（mock 微信通道）。"""
    # P（2026-08-08）：mock 交易日历——close_summary 用真实 tz_now 判断，
    # 周末/节假日跑测试会直接 return（非交易日），测试不得依赖当天为交易日
    monkeypatch.setattr("aiq.common.calendar.is_trade_date", lambda d: True)
    db = SqliteStore(tmp_path / "test.db")
    yesterday = (now() - timedelta(days=1)).isoformat()
    db.execute(
        "INSERT OR REPLACE INTO paper_equity(ts, cash, market_value, total_asset) "
        "VALUES(?,?,?,?)", (yesterday, 900000.0, 0.0, 900000.0))
    pushed = []
    _fake_channel(pushed, monkeypatch)
    monkeypatch.setattr(jobs, "load_config", lambda: _cfg(tmp_path))
    jobs.close_summary()
    assert len(pushed) == 1
    title, text = pushed[0]
    assert "收盘总结" in title
    assert "今日盈亏" in text
    assert "累计" in text
    assert "+100,000" in text                   # 今日盈亏 = 1M - 900k


def test_close_summary_no_history(tmp_path, monkeypatch):
    """无权益历史时按初始资金计算，不抛异常。"""
    monkeypatch.setattr("aiq.common.calendar.is_trade_date", lambda d: True)
    pushed = []
    _fake_channel(pushed, monkeypatch)
    monkeypatch.setattr(jobs, "load_config", lambda: _cfg(tmp_path))
    jobs.close_summary()
    assert len(pushed) == 1
    assert "今日盈亏" in pushed[0][1]
