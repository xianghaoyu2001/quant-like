"""P 系列回归测试：8-3 归一化漂移事故、分布平移稳定性、新闻分、regime、D 配置。

事故复盘（2026-08-03）：605566 原始分 0.2529 稳定，但全市场归一化分 0.998→0.006。
双条件守卫实现（holding_risk_sell）已于 2026-08-16 随否决制重构删除（生产零
调用），其核心教训由下方的分布平移稳定性测试与 rank_normalize 断言延续。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aiq.signals.aggregator import combine, rank_normalize
from aiq.signals.regime import detect_regime, regime_params


# ---------------- 分布平移稳定性（8-3 双条件守卫的延续） ----------------

def test_rank_normalize_unstable_under_market_shift():
    """全市场归一化分位随分布整体平移剧变（605566：0.998→0.006）——这就是
    8-3 事故根因、也是 combine 改用池内分位 + raw_score 语义的理由：
    任何跨周期的分数比较都必须用原始分，不得用全市场归一化分位。"""
    rng = np.random.default_rng(42)
    others_low = {f"60{i:04d}": float(rng.uniform(0.1, 0.2)) for i in range(1000)}
    others_high = {f"60{i:04d}": float(rng.uniform(0.85, 0.95)) for i in range(1000)}
    target = "605566"
    raw = 0.2529  # 8-3 事故的真实原始分（全市场分位变动时纹丝不动）
    scores_low = {target: raw, **others_low}
    scores_high = {target: raw, **others_high}
    full_low = rank_normalize(scores_low)[target]
    full_high = rank_normalize(scores_high)[target]
    assert full_high < 0.05, f"旧全市场归一化在整体上移时应崩到垫底（实际 {full_high:.3f}）"
    assert full_low > 0.9, f"低分布里 target 应在前列（实际 {full_low:.3f}）"


def test_combine_holdings_always_in_output():
    """持仓股无论原始分多低都保留在 combine 输出（池内分位，不被剔除）。"""
    scores = {f"60{i:04d}": float(i) / 1000 for i in range(1, 300)}
    scores["600001"] = 0.001
    recs = combine(scores, holdings={"600001"}, top_k_recommend=5)
    by = {r["symbol"]: r for r in recs}
    assert "600001" in by, "低分持仓股不得从输出消失"
    # 池 = top5 + 持仓 6 只：600001 排末位 → 1/6（average-rank）
    assert by["600001"]["ml_score"] == pytest.approx(1 / 6)
    assert by["600001"]["action"] == "hold"


# ---------------- 新闻分（当前语义：只进 reasons，不进 final） ----------------

def test_news_negative_only_reasons():
    """新闻分不进 final_score（ML 池内分位唯一决策量），原值保留在 news_score。"""
    recs = combine({"600519": 1.0, "600001": 0.1, "600002": 0.2},
                   news_scores={"600519": -0.9})
    r = next(x for x in recs if x["symbol"] == "600519")
    assert r["news_score"] == pytest.approx(-0.9, abs=1e-6)  # 原值保留（信息字段）
    assert any(x.startswith("新闻(-0.90)") for x in r["reasons"])
    assert r["final_score"] == pytest.approx(1.0, abs=1e-6)  # 池内分位，新闻不拖累
    assert r["action"] == "buy"                              # ML top-1 照常候选


def test_news_negative_does_not_force_sell():
    """强利空新闻不驱动 combine 卖出（卖出仅由风控硬规则触发，LLM/ML 隔离）。"""
    recs = combine({"600519": 1.0, "600001": 0.1, "600002": 0.2},
                   news_scores={"600519": -0.9},
                   holdings={"600519"})
    r = next(x for x in recs if x["symbol"] == "600519")
    assert r["action"] != "sell"


# ---------------- regime 检测与参数表 ----------------

def _index_df(closes: list[float]) -> pd.DataFrame:
    n = len(closes)
    return pd.DataFrame({
        "trade_date": pd.bdate_range("2025-01-01", periods=n),
        "close": closes,
    })


def test_regime_detect_bull():
    idx = _index_df([100 + 0.3 * i for i in range(80)])  # 稳定上行
    assert detect_regime(idx, breadth=0.6, zt_avg=80) == "bull"


def test_regime_detect_bear():
    idx = _index_df([200 - 0.5 * i for i in range(80)])  # 持续下行
    assert detect_regime(idx, breadth=0.3, zt_avg=20) == "bear"


def test_regime_detect_neutral_when_conflicting():
    idx = _index_df([100 + 0.3 * i for i in range(80)])  # 趋势向上
    # 宽度极差 + 涨停冷清 → 抵消 → 中性
    assert detect_regime(idx, breadth=0.2, zt_avg=15) == "neutral"


def test_regime_params_override():
    cfg = {
        "signals": {"position_frac": 0.05, "max_frac": 0.15,
                    "buy_top_quantile": 0.95,
                    "regime": {"bull": {"position_frac": 0.08,
                                        "max_positions": 10,
                                        "trailing_stop_pct": 0.15,
                                        "buy_top_quantile": 0.90},
                               "bear": {"position_frac": 0.03}}},
        "risk_rules": {"max_positions": 8, "trailing_stop_pct": 0.10},
    }
    bull = regime_params(cfg, "bull")
    assert bull["position_frac"] == pytest.approx(0.08)
    assert bull["max_positions"] == 10
    assert bull["trailing_stop_pct"] == pytest.approx(0.15)
    assert bull["buy_top_quantile"] == pytest.approx(0.90)
    bear = regime_params(cfg, "bear")
    assert bear["position_frac"] == pytest.approx(0.03)
    assert bear["max_positions"] == 8          # 未覆盖 → 回退基础值
    neu = regime_params(cfg, "neutral")
    assert neu["position_frac"] == pytest.approx(0.05)


# ---------------- D 配置：regime 覆盖 / 趋势确认 / 组合熔断 ----------------

class _FakeView:
    """AggregateStage 用视图：market_index 返回构造的指数日线；bars_bulk_map 空。"""

    def __init__(self, idx: pd.DataFrame):
        self._idx = idx

    def market_index(self, code: str) -> pd.DataFrame:
        return self._idx

    def bars_bulk_map(self, syms: list[str]) -> dict:
        return {}


def _seed_regime_inputs(store, regime: str) -> None:
    """造 detect_regime 所需输入：bull=上行+宽度满+热度高；bear=下行+宽度中+热度低。"""
    store.execute("DELETE FROM limit_up_pool")  # 两次 run 共用同一 store，先清空防残留
    if regime == "bull":
        idx = _index_df([100 + 0.3 * i for i in range(80)])
        chg = [1.0] * 20                                  # 宽度 1.0
        zt_n = 80                                         # 日均涨停 ≥60
    else:
        idx = _index_df([200 - 0.5 * i for i in range(80)])
        chg = [1.0] * 9 + [-1.0] * 11                     # 宽度 0.45（≥0.40 不触发缩仓）
        zt_n = 15                                         # 日均涨停 <30
    rows = []
    for d in pd.bdate_range("2026-07-20", periods=12):
        ds = d.strftime("%Y-%m-%d")
        for i in range(zt_n):
            rows.append({"trade_date": ds, "symbol": f"60{i:04d}",
                         "change_pct": 10.0, "latest_price": 10.0,
                         "turnover_rate": 3.0, "first_limit_time": "092500",
                         "last_limit_time": "093000", "open_times": 1,
                         "limit_stat": "1/1", "flow_amt": 1e8, "is_zt": 1})
    store.executemany(
        "INSERT OR REPLACE INTO limit_up_pool(trade_date, symbol, change_pct, "
        "latest_price, turnover_rate, first_limit_time, last_limit_time, "
        "open_times, limit_stat, flow_amt, is_zt) VALUES(:trade_date,:symbol,"
        ":change_pct,:latest_price,:turnover_rate,:first_limit_time,"
        ":last_limit_time,:open_times,:limit_stat,:flow_amt,:is_zt)", rows)
    return idx, chg


def _agg_ctx(store, regime: str, cycle_id: str):
    from datetime import datetime

    from aiq.pipeline.stages import CycleContext

    cfg = {
        "signals": {
            "buy_threshold": 0.65, "sell_threshold": 0.35,
            "position_frac": 0.05, "max_frac": 0.15,
            "rl_mode": "veto",
            "regime": {"bull": {"position_frac": 0.08},
                       "bear": {"position_frac": 0.03}},
        },
        "risk_rules": {"enabled": True, "max_positions": 8,
                       "trailing_stop_pct": 0.10},
        "paper": {"initial_capital": 1_000_000},
        "paths": {"data_dir": "nonexistent"},  # RL 目录缺失 → 建议为空
        "rl": {"enabled": False},
    }
    idx, chg = _seed_regime_inputs(store, regime)
    ctx = CycleContext(cfg=cfg, store=store, provider=None,
                       now=datetime(2026, 8, 7, 10, 0), cycle_id=cycle_id,
                       dry_run=False, force=True,
                       prog=lambda *a, **k: None)
    ctx.view = _FakeView(idx)
    ctx.predictions = {"600001": 0.9, "600002": 0.5}
    ctx.news_scores = {"600001": 1.0, "600002": 0.0}
    ctx.agent_verdicts = {}
    snap_rows = [{"symbol": "600001", "price": 10.0, "change_pct": chg[0]},
                 {"symbol": "600002", "price": 5.0, "change_pct": chg[1]}]
    for i, c in enumerate(chg[2:], start=2):
        snap_rows.append({"symbol": f"60{i:04d}", "price": 10.0, "change_pct": c})
    ctx.snapshot = pd.DataFrame(snap_rows)
    # 有行业数据 → load_industry_map 不触发东财网络抓取（测试环境无外网）
    store.execute(
        "INSERT OR REPLACE INTO instrument(symbol, name, board, industry) "
        "VALUES('600001','测试','main','食品饮料')")
    return ctx


def test_regime_override_changes_position_frac(store):
    """D 配置：AggregateStage 按 ctx.regime 覆盖 position_frac → target_qty 变化。"""
    from aiq.pipeline.stages import AggregateStage

    def run_agg(regime: str) -> float:
        ctx = _agg_ctx(store, regime, f"t-{regime}")
        AggregateStage().run(ctx)
        row = store.query_one(
            "SELECT target_qty FROM recommendation WHERE cycle_id=? AND symbol='600001'",
            (f"t-{regime}",))
        assert row is not None, "应有买入推荐落库"
        return float(row["target_qty"])

    bull_qty = run_agg("bull")
    bear_qty = run_agg("bear")
    assert bull_qty > bear_qty
    assert bull_qty == pytest.approx(1_000_000 * 0.08 / 10.0)
    assert bear_qty == pytest.approx(1_000_000 * 0.03 / 10.0)


def test_circuit_breaker_drawdown(store):
    """D 配置：组合峰值回撤超阈值 → True（需减半）；空历史/关闭 → False。"""
    from aiq.signals.risk_rules import circuit_breaker_drawdown as cbd

    cfg = {"risk_rules": {"circuit_breaker_drawdown": 0.10}}
    today = "2026-08-07"
    # 无历史 → 不触发（首日安全）
    assert cbd(store, cfg, today, 950_000) is False
    # 造历史峰值 110 万
    store.execute(
        "INSERT INTO paper_equity(ts, cash, market_value, total_asset) "
        "VALUES('2026-08-05', 500000, 600000, 1100000)")
    assert cbd(store, cfg, today, 950_000) is True     # -13.6% ≤ -10%
    assert cbd(store, cfg, today, 1_000_000) is False  # -9.1% > -10%
    # 当日结算行不参与峰值（WHERE ts<? 排除）
    store.execute(
        "INSERT INTO paper_equity(ts, cash, market_value, total_asset) "
        "VALUES('2026-08-07', 500000, 600000, 2000000)")
    assert cbd(store, cfg, today, 950_000) is True     # 峰值仍取历史 110 万
    # 阈值 <=0 → 关闭
    assert cbd(store, {"risk_rules": {"circuit_breaker_drawdown": 0}},
               today, 950_000) is False


def _bars(closes: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"close": closes})


def test_trend_filter_applies_per_stock_even_if_all_candidates_fail():
    """P0-4 回归：全部候选都跌破 MA20 时**仍逐股过滤**（不得整层跳过）。

    旧实现用候选池算通过率（≤5 只 → 0/0.2/…），`pass_rate < 0.15` 等价于
    "本批全灭就关掉过滤"：单只候选跌破 MA20 → pass_rate=0 → 跳过 → 该股照买
    （越弱越不拦）。现在跳过判据只用市场宽度 breadth，正常宽度下逐股执行。
    """
    from aiq.signals.decision import _adaptive_trend_filter

    n = 80
    down = _bars([100.0 - i for i in range(n)])
    # 单只候选跌破 → 必须被拦截（旧实现此处放行 1/1）
    one = [{"symbol": "600001", "action": "buy", "is_candidate": True,
            "confidence": 0.8, "reasons": ["候选"]}]
    out = _adaptive_trend_filter(one, {"600001": down}, "neutral",
                                 breadth=0.50, trend_loose=True)
    assert out[0]["action"] == "hold"
    assert any("趋势过滤" in x for x in out[0]["reasons"])
    # 5 只全跌破 → 全部拦截（旧实现放行 5/5）
    five = {f"60000{i}": down for i in range(5)}
    recs = [{"symbol": s, "action": "buy", "is_candidate": True,
             "confidence": 0.8, "reasons": []} for s in five]
    out = _adaptive_trend_filter(recs, five, "neutral", breadth=0.50)
    assert all(r["action"] == "hold" for r in out)


def test_trend_filter_skips_when_market_breadth_collapses():
    """极端行情跳过判据 = 市场宽度（独立于候选池）：breadth <15% → 全部放行。"""
    from aiq.signals.decision import _adaptive_trend_filter

    n = 80
    down = _bars([100.0 - i for i in range(n)])
    five = {f"60000{i}": down for i in range(5)}
    recs = [{"symbol": s, "action": "buy", "is_candidate": True,
             "confidence": 0.8, "reasons": []} for s in five]
    out = _adaptive_trend_filter(recs, five, "neutral", breadth=0.10)
    assert all(r["action"] == "buy" for r in out)
    # 宽度恰好 0.15（阈值边界）→ 不跳过，逐股过滤
    out2 = _adaptive_trend_filter(
        [{"symbol": s, "action": "buy", "is_candidate": True,
          "confidence": 0.8, "reasons": []} for s in five], five, "neutral",
        breadth=0.15)
    assert all(r["action"] == "hold" for r in out2)


def test_trend_filter_filters_downtrend_stock():
    """多头市场（正常宽度）→ 未站上 MA20/MA60 的个股降级 hold。"""
    from aiq.signals.decision import _adaptive_trend_filter

    n = 80
    up = _bars([100.0 + i for i in range(n)])
    down = _bars([100.0 - i for i in range(n)])
    bars_map = {f"6000{i:02d}": up for i in range(7)}
    bars_map["600100"] = down        # 8 只中 1 只下跌
    recs = [{"symbol": s, "action": "buy", "is_candidate": True,
             "confidence": 0.8, "reasons": []} for s in bars_map]
    out = _adaptive_trend_filter(recs, bars_map, "neutral", breadth=0.55)
    by = {r["symbol"]: r for r in out}
    assert by["600100"]["action"] == "hold"
    assert any("趋势过滤" in x for x in by["600100"]["reasons"])
    assert by["600000"]["action"] == "buy"


def test_trend_filter_skips_in_bear():
    """regime=bear → 极端行情跳过过滤，全部买入放行（模型信号优先）。"""
    from aiq.signals.decision import _adaptive_trend_filter

    n = 80
    down = _bars([100.0 - i for i in range(n)])
    recs = [{"symbol": "600001", "action": "buy", "is_candidate": True,
             "confidence": 0.8, "reasons": []}]
    out = _adaptive_trend_filter(recs, {"600001": down}, "bear",
                                 breadth=0.40)
    assert out[0]["action"] == "buy"


def test_trend_filter_passes_when_insufficient_data():
    """数据不足（<61 根）→ 跳过该股过滤，不误杀买入。"""
    from aiq.signals.decision import _adaptive_trend_filter

    closes = [100.0 - i for i in range(30)]   # 下跌但数据不足
    recs = [{"symbol": "600001", "action": "buy", "is_candidate": True,
             "confidence": 0.8, "reasons": []}]
    out = _adaptive_trend_filter(recs, {"600001": _bars(closes)}, "neutral",
                                 breadth=0.50)
    assert out[0]["action"] == "buy"



