"""回测-模拟盘对账与信号归因（P1-4.5）。

对账：同一时间窗内回测成交 vs 模拟盘成交逐笔比对，输出差异原因统计。
归因：每周期信号按"ML 独有 / LLM 修正 / RL 否决"拆分——若只听 ML 会买什么、
实际买了什么、两者收益差多少（signal 表已含全部分量分数）。

运行：python scripts/reconcile.py [--days 30]
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from aiq.common.timezone import now  # noqa: E402
from aiq.config import load_config  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402


def reconcile_trades(store: SqliteStore, days: int = 30) -> None:
    """回测成交 vs 模拟盘成交逐笔对账。"""
    since = (now() - pd.Timedelta(days=days)).isoformat()
    bt = store.query(
        "SELECT ts, symbol, side, price, qty FROM backtest_trade "
        "WHERE ts>=? ORDER BY ts", (since,))
    pt = store.query(
        "SELECT ts, symbol, side, price, qty FROM paper_trade "
        "WHERE ts>=? ORDER BY ts", (since,))
    bt_syms = {(r["symbol"], r["side"]) for r in bt}
    pt_syms = {(r["symbol"], r["side"]) for r in pt}
    print(f"窗口 {days} 天：回测成交 {len(bt)} 笔 / 模拟盘成交 {len(pt)} 笔")
    only_bt = bt_syms - pt_syms
    only_pt = pt_syms - bt_syms
    print(f"仅回测有（模拟盘未成交）: {len(only_bt)} 对")
    for s, side in sorted(only_bt)[:10]:
        print(f"  {s} {side}")
    print(f"仅模拟盘有（回测未成交）: {len(only_pt)} 对")
    for s, side in sorted(only_pt)[:10]:
        print(f"  {s} {side}")
    # 回测价 vs 模拟盘价（同 symbol+side 取平均差异）
    if bt and pt:
        bdf = pd.DataFrame(bt).groupby(["symbol", "side"]).agg(
            price=("price", "mean"), qty=("qty", "sum")).reset_index()
        pdf = pd.DataFrame(pt).groupby(["symbol", "side"]).agg(
            price=("price", "mean"), qty=("qty", "sum")).reset_index()
        m = bdf.merge(pdf, on=["symbol", "side"], suffixes=("_bt", "_pt"))
        if len(m):
            m["price_diff_pct"] = (m["price_bt"] / m["price_pt"] - 1) * 100
            print(f"\\n成交价差异（回测/模拟盘，均值 {m['price_diff_pct'].mean():.2f}%，"
                  f"中位 {m['price_diff_pct'].median():.2f}%）")
            print(m.sort_values("price_diff_pct", key=abs, ascending=False)
                  .head(8).to_string(index=False))


def signal_attribution(store: SqliteStore, days: int = 30) -> None:
    """信号归因：ML 独有 vs LLM 修正 vs RL 否决。"""
    since = (now() - pd.Timedelta(days=days)).isoformat()
    rows = store.query(
        "SELECT cycle_id, symbol, ml_score, news_score, rl_weight, final_score, "
        "action, confidence, is_candidate FROM signal WHERE ts>=? "
        "AND action IN ('buy','sell')", (since,))
    if not rows:
        print(f"\\n最近 {days} 天无买卖信号")
        return
    sdf = pd.DataFrame(rows)
    n = len(sdf)
    # ML 独有触发：无新闻无 agent 裁定（最终分 ≈ w_ml*ml 且 >= 阈值）
    ml_only = sdf[sdf["news_score"].isna() & (sdf["rl_weight"] == 0)]
    # RL 否决的买入（rl_weight <= -0.05 被 veto 后 action 非 buy）
    vetoed = sdf[sdf["rl_weight"] <= -0.05]
    # LLM 修正：news_score 非空（新闻/裁定参与）
    llm_touched = sdf[sdf["news_score"].notna()]
    print(f"\\n最近 {days} 天买卖信号 {n} 条：")
    print(f"  ML 独有触发（无新闻/裁定参与）: {len(ml_only)} ({len(ml_only) / n:.0%})")
    print(f"  LLM 参与（有新闻情绪或裁定）: {len(llm_touched)} ({len(llm_touched) / n:.0%})")
    print(f"  RL 建议减持（否决/压制）: {len(vetoed)} ({len(vetoed) / n:.0%})")
    if len(vetoed):
        print(vetoed[["cycle_id", "symbol", "ml_score", "rl_weight", "action"]]
              .head(10).to_string(index=False))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=30)
    args = parser.parse_args()
    cfg = load_config()
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    reconcile_trades(store, args.days)
    signal_attribution(store, args.days)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
