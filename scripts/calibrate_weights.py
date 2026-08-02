"""信号聚合权重校准（P1-9）：用 signal 历史 + 已实现收益计算各分量 IC 并推导权重。

运行：python scripts/calibrate_weights.py [--days 90]
输出：ml / news / agent 三分量的逐日平均 IC（与已实现超额收益的 Spearman），
并按 IC 比例给出建议权重，供人工填入 config（当前默认 0.45/0.3/0.25）。
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from aiq.common.timezone import now  # noqa: E402
from aiq.config import load_config  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402
from aiq.ml import registry  # noqa: E402
from aiq.signals.aggregator import ACTION_SCORE  # noqa: E402

COMPONENTS = ("ml_score", "news_score", "agent_sig")


def calibrate(store: SqliteStore, cfg: dict, days: int = 90,
              label_h: int = 5) -> dict | None:
    """返回 {ic: {分量: 平均IC}, weights: {分量: 建议权重}, n_signals, n_days}。"""
    since = (now() - pd.Timedelta(days=days)).isoformat()
    signals = store.query(
        "SELECT cycle_id, ts, symbol, ml_score, news_score "
        "FROM signal WHERE ts>=?", (since,))
    if not signals:
        return None
    sdf = pd.DataFrame(signals)
    verdicts = store.query(
        "SELECT cycle_id, symbol, action, conviction FROM agent_verdict")
    if verdicts:
        sdf = sdf.merge(pd.DataFrame(verdicts), on=["cycle_id", "symbol"],
                        suffixes=("", "_agent"), how="left")
        sdf["agent_sig"] = (sdf["action"].map(ACTION_SCORE).fillna(0.0)
                            * sdf["conviction"].fillna(0.0))
    else:
        sdf["agent_sig"] = 0.0
    sdf["dstr"] = sdf["ts"].str[:10]

    # 已实现前向收益（as-of：信号日之后 label_h 个交易日）
    dv = registry.current_data_version()
    dates = sorted(sdf["dstr"].unique())
    lo = (pd.Timestamp(min(dates)) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    hi = (pd.Timestamp(max(dates)) + pd.Timedelta(days=label_h * 2 + 10)).strftime("%Y-%m-%d")
    bars = pd.DataFrame(store.query(
        "SELECT symbol, trade_date, close FROM daily_bar "
        "WHERE data_version=? AND trade_date>=? AND trade_date<=?",
        (dv, lo, hi)))
    if bars.empty:
        return None
    bars["trade_date"] = pd.to_datetime(bars["trade_date"])
    groups = {sym: (g["trade_date"].to_numpy(), g["close"].to_numpy())
              for sym, g in bars.groupby("symbol", sort=False)}

    ics: dict[str, list[float]] = {c: [] for c in COMPONENTS}
    for d in dates:
        sub = sdf[sdf["dstr"] == d]
        if len(sub) < 20:
            continue
        realized = {}
        for _, r in sub.iterrows():
            g = groups.get(r["symbol"])
            if g is None:
                continue
            tdates, tcloses = g
            pos = int(np.searchsorted(tdates, pd.Timestamp(d), side="right")) - 1
            if pos < 0 or pos + label_h >= len(tdates):
                continue
            ct = float(tcloses[pos])
            realized[r["symbol"]] = float(tcloses[pos + label_h]) / ct - 1.0
        if len(realized) < 20:
            continue
        rr = pd.Series(realized)
        rr = rr - rr.mean()                       # 超额收益口径
        for c in COMPONENTS:
            ss = sub.set_index("symbol")[c].reindex(rr.index)
            mask = ss.notna() & rr.notna() & (ss.abs() > 1e-12)
            if mask.sum() < 20:
                continue
            ic, _ = spearmanr(ss[mask], rr[mask])
            if not np.isnan(ic):
                ics[c].append(ic)

    ic_mean = {c: float(np.mean(v)) if v else 0.0 for c, v in ics.items()}
    pos_ic = {c: max(v, 0.0) for c, v in ic_mean.items()}
    total = sum(pos_ic.values())
    weights = {c: round(v / total, 3) for c, v in pos_ic.items()} if total > 0 else {}
    return {"ic": ic_mean, "weights": weights,
            "n_signals": int(len(sdf)), "n_days": len(dates)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=90)
    args = parser.parse_args()
    cfg = load_config()
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    res = calibrate(store, cfg, days=args.days, label_h=int(cfg["ml"]["label_h"]))
    if res is None:
        print("信号/行情样本不足，无法校准")
        return 1
    print(f"样本: {res['n_signals']} 条信号 / {res['n_days']} 个信号日")
    print(f"{'分量':<10}{'平均IC':>10}{'建议权重':>10}{'当前权重':>10}")
    cur = {"ml_score": 0.45, "news_score": 0.30, "agent_sig": 0.25}
    for c in COMPONENTS:
        print(f"{c:<10}{res['ic'][c]:>10.3f}"
              f"{res['weights'].get(c, 0):>10.3f}{cur[c]:>10.3f}")
    if res["weights"]:
        print("建议 config.yaml -> signals: {w_ml, w_news, w_agent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
