# -*- coding: utf-8 -*-
"""T4 行业暴露（组合层约束）测试 —— 2026-10-23。

覆盖三层：
1. `aggregator._industry_capped_picks` / `combine`：行业计数上限 + **次优补位**
   （名额不丢），关闭时与旧行为逐位一致；
2. `decision.build_decision_chain`：行业感知选股**默认关闭**，必须显式
   `industry_selection.enabled=true` 才生效（P2-15：研究侧 t=1.50 未达采纳线，
   且生产从未实际走过该路径，不能靠默认值首次激活未验证行为）；
3. `decision._industry_beta_gate`：默认关闭；开启后按 "skip / downsize" 降仓，
   且实测方向为负（docstring 记录），测试只锁定"开关语义"不锁定收益方向。
"""

from __future__ import annotations

import pandas as pd
import pytest

from aiq.signals.aggregator import _industry_capped_picks, _normalize_pool, combine
from aiq.signals.decision import (build_decision_chain, _industry_beta_gate,
                                  _selection_industry_map)


# ---------------------------------------------------------------- helpers
class _FakeStore:
    """最小 store：行业查询返回固定映射，其余 SQL 返回空。"""

    def __init__(self, industries: dict[str, str] | None = None):
        self.industries = industries or {}

    def query(self, sql: str, params=()):  # noqa: ARG002
        if "FROM instrument" in sql:
            return [{"symbol": s, "industry": i}
                    for s, i in self.industries.items()]
        return []

    def query_one(self, sql: str, params=()):  # noqa: ARG002
        return None


def _chain(cfg_signals: dict, ml: dict, *, features=None, store=None,
           holdings=None, top_k: int | None = None):
    cfg = {"signals": dict(cfg_signals), "risk_rules": {}}
    if top_k is not None:
        cfg["signals"]["top_k_recommend"] = top_k
    recs, _regime = build_decision_chain(
        cfg, ml, features=features, news_scores=None, agent_verdicts=None,
        holdings=holdings or set(), store=store, now=None, cycle_id="t",
        persist_regime=False)
    return recs


def _buys(recs):
    return {r["symbol"] for r in recs if r["action"] == "buy"}


# ---------------------------------------------------------------- 1. combine
def test_industry_cap_backfills_slots_instead_of_dropping_them():
    """top-3 里 3 只同行业 + cap=2 → 仍是 3 只买入（第 3 只由次优行业补位）。

    旧行为（先选 top-3 再降级）只会留 2 只 —— 星轨 4 个仓位时等于 25% 资金闲置。
    """
    scores = {"a1": 0.99, "a2": 0.98, "a3": 0.97, "b1": 0.50, "c1": 0.40}
    ind = {"a1": "A", "a2": "A", "a3": "A", "b1": "B", "c1": "C"}
    recs = combine(scores, top_k_recommend=3, industry_map=ind, max_per_industry=2)
    assert _buys(recs) == {"a1", "a2", "b1"}, "补位失败：名额被丢掉"
    # 补位股必须有非零 final_score（否则落库成"分 0.00 的买入"）
    by = {r["symbol"]: r for r in recs}
    assert by["b1"]["final_score"] > 0
    assert any("行业补位" in x for x in by["b1"]["reasons"])
    assert any("行业上限 2" in x for x in by["a1"]["reasons"])


def test_industry_cap_one_per_industry():
    scores = {"a1": 0.9, "a2": 0.8, "b1": 0.7, "b2": 0.6}
    ind = {"a1": "A", "a2": "A", "b1": "B", "b2": "B"}
    recs = combine(scores, top_k_recommend=2, industry_map=ind, max_per_industry=1)
    assert _buys(recs) == {"a1", "b1"}


def test_industry_cap_default_off_identical_to_legacy():
    """不传 industry_map / cap=0 → 与旧实现逐位一致（回归锁）。"""
    scores = {"a1": 0.99, "a2": 0.98, "a3": 0.97, "b1": 0.5}
    ind = {"a1": "A", "a2": "A", "a3": "A", "b1": "B"}
    legacy = combine(scores, top_k_recommend=3)
    off1 = combine(scores, top_k_recommend=3, industry_map=None, max_per_industry=2)
    off2 = combine(scores, top_k_recommend=3, industry_map=ind, max_per_industry=0)
    for got in (off1, off2):
        assert [r["symbol"] for r in got] == [r["symbol"] for r in legacy]
        assert _buys(got) == _buys(legacy) == {"a1", "a2", "a3"}


def test_industry_cap_excludes_holdings_from_new_buys():
    """持仓股不占新买名额（它随后会被"已持仓，不加仓"降级 → 名额丢失）。"""
    scores = {"h1": 0.99, "a1": 0.9, "a2": 0.8, "b1": 0.7}
    ind = {"h1": "A", "a1": "A", "a2": "A", "b1": "B"}
    recs = combine(scores, holdings={"h1"}, top_k_recommend=2,
                   industry_map=ind, max_per_industry=1)
    assert _buys(recs) == {"a1", "b1"}.difference() or _buys(recs) <= {"a1", "b1"}
    assert _buys(recs) == {"a1", "b1"}   # 去掉持仓后每行业 1 只，正好 2 只
    by = {r["symbol"]: r for r in recs}
    assert by["h1"]["action"] == "hold"


def test_industry_cap_unknown_industry_not_capped():
    """没有行业映射的标的不设上限（无法归因时不误杀）。"""
    scores = {"x1": 0.9, "x2": 0.8, "x3": 0.7, "a1": 0.6}
    ind = {"a1": "A"}            # x1..x3 未映射
    recs = combine(scores, top_k_recommend=3, industry_map=ind, max_per_industry=1)
    assert _buys(recs) == {"x1", "x2", "x3"}


def test_capped_picks_short_when_candidates_exhausted():
    """候选不足时允许少于 k（不硬凑）。"""
    scores = {"a1": 0.9, "a2": 0.8}
    picks = _industry_capped_picks(scores, 5, {"a1": "A", "a2": "A"}, 1)
    assert picks == ["a1"]


def test_normalize_pool_pool_extra_keeps_backfill_score():
    scores = {"a1": 0.9, "a2": 0.8, "a3": 0.7, "b1": 0.1}
    base = _normalize_pool(scores, top_k=2)
    assert base["b1"] == 0.0
    got = _normalize_pool(scores, top_k=2, pool_extra={"b1"})
    assert got["b1"] > 0.0


# ---------------------------------------------------------------- 2. chain
def test_chain_industry_selection_requires_explicit_enable():
    """P2-15：行业感知选股**默认关闭**——未配置 industry_selection 时走纯分数 top-K。

    旧实现 `enabled` 缺省为 `_ind_cap > 0`（即 max_per_industry_topk>0 就开），
    与 combine 的 docstring"默认关闭 = 与旧行为逐位一致"直接矛盾。
    研究侧该改动净 alpha t=1.50 未达采纳线（≥2.5），生产库 0 条"行业补位"理由
    = 从未实际运行过；靠默认值在新构建上首次激活未验证行为是不可接受的。
    """
    ml = {"688001": 0.99, "688002": 0.98, "688003": 0.97,
          "600001": 0.50, "300001": 0.40}
    ind = {"688001": "A", "688002": "A", "688003": "A",
           "600001": "B", "300001": "C"}
    recs = _chain({"top_k_recommend": 3, "max_per_industry_topk": 2},
                  ml, store=_FakeStore(ind))
    assert _buys(recs) == {"688001", "688002", "688003"}, \
        "未显式开启时必须回到纯分数 top-K（P2-15）"


def test_chain_industry_selection_works_when_explicitly_enabled():
    """显式开启后，行业上限 + 次优补位仍然生效（能力本身没被删掉）。"""
    ml = {"688001": 0.99, "688002": 0.98, "688003": 0.97,
          "600001": 0.50, "300001": 0.40}
    ind = {"688001": "A", "688002": "A", "688003": "A",
           "600001": "B", "300001": "C"}
    recs = _chain({"top_k_recommend": 3, "max_per_industry_topk": 2,
                   "industry_selection": {"enabled": True,
                                          "max_per_industry": 2}},
                  ml, store=_FakeStore(ind))
    assert _buys(recs) == {"688001", "688002", "600001"}


def test_chain_industry_selection_explicit_off_is_legacy():
    ml = {"688001": 0.99, "688002": 0.98, "688003": 0.97,
          "600001": 0.50}
    ind = {"688001": "A", "688002": "A", "688003": "A", "600001": "B"}
    recs = _chain({"top_k_recommend": 3, "max_per_industry_topk": 2,
                   "industry_selection": {"enabled": False}}, ml,
                  store=_FakeStore(ind))
    assert _buys(recs) == {"688001", "688002", "688003"}, \
        "显式关闭必须回到纯分数 top-K"


def test_chain_industry_selection_without_store_falls_back():
    """store=None（回测/单测旧调用）→ 拿不到行业映射 → 纯分数，不崩。"""
    ml = {"688001": 0.99, "688002": 0.98, "688003": 0.97}
    recs = _chain({"top_k_recommend": 3, "max_per_industry_topk": 2}, ml, store=None)
    assert _buys(recs) == {"688001", "688002", "688003"}


def test_selection_industry_map_returns_none_without_rows():
    assert _selection_industry_map(_FakeStore({})) is None
    assert _selection_industry_map(None) is None
    assert _selection_industry_map(_FakeStore({"600001": "银行Ⅱ"})) == {
        "600001": "银行Ⅱ"}


def test_chain_posthoc_cap_is_idempotent_after_selection():
    """选股阶段已限行业 → risk_rules 的事后配额不再改动任何 action（幂等）。"""
    from aiq.signals.risk_rules import enforce_topk_industry_cap
    ml = {"688001": 0.99, "688002": 0.98, "688003": 0.97,
          "600001": 0.5, "300001": 0.4}
    ind = {"688001": "A", "688002": "A", "688003": "A", "600001": "B", "300001": "C"}
    # P2-15：选股阶段默认关闭，本用例测"选股已限行业"的幂等，需显式开启
    recs = _chain({"top_k_recommend": 3, "max_per_industry_topk": 2,
                   "industry_selection": {"enabled": True,
                                          "max_per_industry": 2}}, ml,
                  store=_FakeStore(ind))
    before = {r["symbol"]: r["action"] for r in recs}
    after = {r["symbol"]: r["action"]
             for r in enforce_topk_industry_cap(recs, ind, max_per=2, top_k=3)}
    assert before == after


# ---------------------------------------------------------------- 3. beta gate
def _features(ind_ret: dict[str, float], per_ind: int = 3) -> pd.DataFrame:
    rows = []
    for i, (ind, r) in enumerate(ind_ret.items()):
        for j in range(per_ind):
            rows.append({"symbol": f"{i+1:02d}{j:02d}zz", "f_ret_20": r,
                         "_ind": ind})
    return pd.DataFrame(rows)


def _recs_for(features: pd.DataFrame, industries: dict[str, str],
              n: int = 4) -> list[dict]:
    syms = [s for s in features["symbol"].tolist()
            if industries.get(s)][: n]
    return [{"symbol": s, "action": "buy", "is_candidate": True,
             "final_score": 1.0 - i * 0.1, "reasons": []}
            for i, s in enumerate(syms)]


def _setup(weak_is_basket: bool = True):
    ind_ret = {"W": -0.15, "S1": 0.10, "S2": 0.08, "S3": 0.06, "S4": 0.04}
    feats = _features(ind_ret)
    industries = {row["symbol"]: row["_ind"] for _, row in feats.iterrows()}
    if not weak_is_basket:
        # 强行业放前面：_recs_for 取前 4 只（= 第 1 个行业 3 只 + 第 2 个行业 1 只），
        # 篮子中位 0.16 > 全行业中位 0.12 → 相对动量 +4% > -5%，闸门应放行。
        ind_ret = {"W1": 0.16, "W2": 0.14, "W3": 0.12, "W4": 0.10, "W5": 0.02}
        feats = _features(ind_ret)
        industries = {row["symbol"]: row["_ind"] for _, row in feats.iterrows()}
    recs = _recs_for(feats, industries, n=4)
    return feats, industries, recs


def test_beta_gate_off_by_default():
    feats, ind, recs = _setup(weak_is_basket=True)
    _industry_beta_gate(recs, feats, ind, {}, "t")          # 空配置
    _industry_beta_gate(recs, feats, ind, {"enabled": False}, "t")
    assert all(r["action"] == "buy" for r in recs)


def test_beta_gate_skip_demotes_all_buys_when_industry_momentum_weak():
    feats, ind, recs = _setup(weak_is_basket=True)
    _industry_beta_gate(recs, feats, ind,
                        {"enabled": True, "action": "skip",
                         "min_rel_momentum": -0.05}, "t")
    assert all(r["action"] == "hold" for r in recs)
    assert all(any("行业贝塔闸门" in x for x in r["reasons"]) for r in recs)


def test_beta_gate_downsize_keeps_half():
    feats, ind, recs = _setup(weak_is_basket=True)
    _industry_beta_gate(recs, feats, ind,
                        {"enabled": True, "action": "downsize",
                         "min_rel_momentum": -0.05}, "t")
    kept = [r for r in recs if r["action"] == "buy"]
    assert len(kept) == (len(recs) + 1) // 2
    # 保留的是分数最高的
    assert kept[0]["final_score"] >= kept[-1]["final_score"]


def test_beta_gate_untouched_when_basket_momentum_ok():
    feats, ind, recs = _setup(weak_is_basket=False)
    _industry_beta_gate(recs, feats, ind,
                        {"enabled": True, "action": "skip",
                         "min_rel_momentum": -0.05}, "t")
    assert all(r["action"] == "buy" for r in recs)


def test_beta_gate_missing_feature_is_noop():
    recs = [{"symbol": "000001", "action": "buy", "is_candidate": True,
             "final_score": 1.0, "reasons": []}]
    _industry_beta_gate(recs, None, {"000001": "银行Ⅱ"},
                        {"enabled": True, "action": "skip"}, "t")
    assert recs[0]["action"] == "buy"


def test_chain_beta_gate_only_when_enabled():
    """链级：默认不启用；显式启用且行业动量为负 → 本批降级。"""
    feats, ind, recs = _setup(weak_is_basket=True)
    ml = {r["symbol"]: r["final_score"] for r in recs}
    cfg_off = {"top_k_recommend": 4, "max_per_industry_topk": 0,
               "industry_selection": {"enabled": False}}
    out_off = _chain(cfg_off, ml, features=feats[["symbol", "f_ret_20"]],
                     store=_FakeStore(ind))
    assert _buys(out_off)
    cfg_on = {"top_k_recommend": 4, "max_per_industry_topk": 0,
              "industry_selection": {"enabled": False},
              "industry_beta": {"enabled": True, "action": "skip",
                                "min_rel_momentum": -0.05}}
    out_on = _chain(cfg_on, ml, features=feats[["symbol", "f_ret_20"]],
                    store=_FakeStore(ind))
    assert _buys(out_on) == set()
