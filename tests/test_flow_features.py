# -*- coding: utf-8 -*-
"""资金流特征加载（M6）：净流入/成交额 比率特征的行为锁定。

覆盖：正常比率计算、amount=0 / None 守卫、原始绝对值列并存。
"""

from __future__ import annotations


class FakeStore:
    """按 SQL 关键字返回罐头数据的假 store。"""

    def query(self, sql: str, params=None):
        # 2026-10-26：load_sentiment_by_date 的资金流 JOIN 已加 data_version
        # 参数（Codex 特征审计 四.2：双版本共存下会匹配多行日线）。桩函数
        # 接受并可忽略 params。
        self._params = params
        if "fund_flow_daily" in sql:
            return [
                {"td": "2026-08-21", "sym": "600519", "mn": 1.5e8,
                 "sln": 1.0e8, "ln": 0.5e8, "amt": 2e9},
                {"td": "2026-08-21", "sym": "000001", "mn": -5e6,
                 "sln": None, "ln": None, "amt": 0},
                {"td": "2026-08-21", "sym": "300001", "mn": 3e5,
                 "sln": 1e5, "ln": 2e5, "amt": None},
            ]
        if "limit_up_pool" in sql:
            return []
        if "lhb_record" in sql:
            return []
        return []


def test_load_sentiment_ratio_and_guards():
    from aiq.features.pipeline import load_sentiment_by_date

    out = load_sentiment_by_date(FakeStore())
    day = out["2026-08-21"]
    # 正常：比率 = 主力净流入 / 成交额
    assert abs(day["600519"]["f_main_net_ratio"] - 0.075) < 1e-9
    assert day["600519"]["f_main_net"] == 1.5e8          # 原始列并存
    # amount=0 → 无比率键（守卫生效，不产生 inf）
    assert "f_main_net_ratio" not in day["000001"]
    assert day["000001"]["f_main_net"] == -5e6
    # amount=None → 同样无比率键
    assert "f_main_net_ratio" not in day["300001"]
