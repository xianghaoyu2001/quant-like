"""v2 切换校验：区分「数据损伤」与「合法事件」。

## 为什么需要区分

v2 重建后仍有极少数"制度上不可能"的日收益，但它们是**真实事件**，不是脏数据：
  · 长期停牌复牌首日（如 000792 盐湖股份 2021-08-10，停牌 14 个月后 +306%）
  · 新股上市前 5 个交易日（创业板/科创板**无涨跌幅限制**）
  · 退市整理期首日（无涨跌幅限制）
把这几类排除后剩下的才是真损伤。

## 切换判据（审查方案 P0-1）

1. 覆盖 ≥99% 的 active symbol；
2. 排除合法事件后的「真·不可能收益」数接近 0；
3. 与 v1 同窗口对比，跳变数显著更低。

用法::

    python scripts/validate_v2.py                     # 全量校验
    python scripts/validate_v2.py --dv v1             # 只校验 v1（对照）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _limit_pct(sym: str) -> float:
    s = str(sym)
    if s.startswith(("688", "689", "300", "301", "302")):
        return 0.20
    if s.startswith(("8", "4", "92")):      # 北交所 30%
        return 0.30
    return 0.10


def analyse(store, dv: str, start: str = "2020-01-01") -> dict:
    bars = pd.DataFrame(store.query(
        "SELECT symbol, trade_date, close, source FROM daily_bar "
        "WHERE data_version=? AND trade_date>=? ORDER BY symbol, trade_date",
        (dv, start)))
    if bars.empty:
        return {"dv": dv, "rows": 0}
    bars["close"] = pd.to_numeric(bars["close"], errors="coerce")
    bars = bars[bars["close"] > 0].reset_index(drop=True)

    g = bars.groupby("symbol", sort=False)
    bars["ret"] = g["close"].pct_change()
    bars["prev_src"] = g["source"].shift(1)
    bars["day_idx"] = g.cumcount()
    # 停牌判定：与上一交易日的**日历间隔** >10 自然日视为长期停牌后复牌
    _d = pd.to_datetime(bars["trade_date"])
    bars["gap_days"] = _d.groupby(bars["symbol"], sort=False).diff().dt.days

    bars["lim"] = bars["symbol"].map(_limit_pct)
    bad = bars[bars["ret"].abs() > bars["lim"] * 1.2].dropna(subset=["ret"]).copy()

    # 合法事件
    bad["is_ipo_5d"] = bad["day_idx"] < 5
    bad["is_resume"] = bad["gap_days"].fillna(0) > 10
    bad["is_legit"] = bad["is_ipo_5d"] | bad["is_resume"]
    bad["src_switch"] = bad["source"] != bad["prev_src"]
    real = bad[~bad["is_legit"]]

    return {
        "dv": dv,
        "rows": int(len(bars)),
        "symbols": int(bars["symbol"].nunique()),
        "bad_all": int(len(bad)),
        "bad_legit": int(bad["is_legit"].sum()),
        "bad_real": int(len(real)),
        "bad_real_pct": float(len(real) / max(len(bars), 1)),
        "bad_real_src_switch": int(real["src_switch"].sum()),
        "worst": real.reindex(real["ret"].abs().sort_values(ascending=False)
                              .index).head(10),
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dv", default="v2")
    ap.add_argument("--start", default="2020-01-01")
    args = ap.parse_args(argv[1:])

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore

    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])

    # 判据分母只算**交易池内**的标的：北交所（920/8xx/4xx）baostock 不支持、
    # 且本系统的 universe.boards 里也没有它（见 config.yaml profiles.*.boards），
    # 把它们算进分母会让判据永远不可能达标——那是"不支持"而不是"数据损伤"。
    act_rows = store.query(
        "SELECT symbol FROM instrument WHERE status='active'")
    active_all = len(act_rows)
    _trade = [r["symbol"] for r in act_rows
              if not str(r["symbol"]).startswith(("920", "8", "4"))]
    active = len(_trade)
    res = analyse(store, args.dv, args.start)
    if not res.get("rows"):
        print(f"[{args.dv}] 无数据")
        return 1

    # 覆盖只对交易池内标的计算
    v2_syms = {r["symbol"] for r in store.query(
        "SELECT DISTINCT symbol FROM daily_bar WHERE data_version=?", (args.dv,))}
    covered = len(v2_syms & set(_trade))
    cover = covered / max(active, 1)
    print(f"=== {args.dv} 校验（窗口 {args.start} ~ 至今）===")
    print(f"  覆盖(交易池): {covered:,} / {active:,} = {cover:.1%}"
          f"  {'OK' if cover >= 0.99 else '不足 99%（切换判据未满足）'}")
    print(f"  全 active: {res['symbols']:,} / {active_all:,}"
          f"（差额主要为北交所 {active_all - active} 只，源不支持且不在交易池）")
    print(f"  总行数: {res['rows']:,}")
    print(f"  超涨跌幅限制的日收益: {res['bad_all']:,} 行")
    print(f"    其中合法事件（新股前5日/长期停牌复牌）: {res['bad_legit']:,}")
    print(f"    **真·数据损伤**: {res['bad_real']:,} 行 = {res['bad_real_pct']:.4%}"
          f"（其中源切换处 {res['bad_real_src_switch']:,}）")
    if res["bad_real"]:
        print("  最严重的真损伤:")
        for r in res["worst"].itertuples():
            print(f"    {r.symbol} {r.trade_date} {r.ret * 100:+.1f}% "
                  f"close={r.close} src={r.source}")
    ok = cover >= 0.99 and res["bad_real_pct"] < 0.001
    print(f"\n判据: 覆盖≥99% 且 真损伤<0.1% → {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
