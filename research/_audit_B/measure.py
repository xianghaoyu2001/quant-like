# -*- coding: utf-8 -*-
"""审计用：实测覆盖率 + 逐点/批量等价性（只读生产库）。

与仓库 `load_sentiment_by_date` 的唯一差异：本脚本的 FakeStore 给情绪查询
加了 trade_date 下界（>= START）。生产代码没有该下界——这是审计发现之一
（见报告 P0），这里加界只是为了让测量能在 16GB 机器上跑完。
"""
from __future__ import annotations

import functools
import sqlite3
import sys
import time

import numpy as np
import pandas as pd

DB = "E:/aiq-portable/data/aiq.db"
START = "2025-03-01"
ASOF = "2026-09-29"
SAMPLE = 250


def log(*a):
    print(*a, flush=True)


def q(sql, params=()):
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        cur = con.execute(sql, params)
        return [dict(r) for r in cur.fetchall()]
    finally:
        con.close()


def timed(name):
    def deco(fn):
        @functools.wraps(fn)
        def wrap(*a, **k):
            t0 = time.time()
            r = fn(*a, **k)
            log(f"  [{name}] {time.time()-t0:.1f}s")
            return r
        return wrap
    return deco


def main():
    t_all = time.time()
    dvs = q("SELECT data_version, COUNT(*) n FROM daily_bar GROUP BY data_version")
    dv = max(dvs, key=lambda r: r["n"])["data_version"]
    log("dv =", dv)

    bars = pd.DataFrame(q(
        """SELECT symbol, trade_date, open, high, low, close, volume, amount,
                  limit_up, limit_down, suspended
           FROM daily_bar WHERE trade_date >= ? AND data_version = ?""",
        (START, dv)))
    for c in ("open", "high", "low", "close", "volume", "amount",
              "limit_up", "limit_down"):
        bars[c] = pd.to_numeric(bars[c], errors="coerce")
    bars["trade_date"] = pd.to_datetime(bars["trade_date"])
    log("bars", len(bars), bars.symbol.nunique(), "syms")

    idx = pd.DataFrame(q(
        """SELECT trade_date, close FROM daily_bar
           WHERE symbol='000300' AND data_version=? AND trade_date >= ?""",
        (dv, "2023-01-01")))
    idx["close"] = pd.to_numeric(idx["close"], errors="coerce")
    idx["trade_date"] = pd.to_datetime(idx["trade_date"])
    log("index", len(idx))

    bars_map = {s: g.sort_values("trade_date").reset_index(drop=True)
                for s, g in bars.groupby("symbol")}
    inst = q("SELECT symbol, industry FROM instrument")
    ind_map = {r["symbol"]: r["industry"] for r in inst if r["industry"]}

    fund = pd.DataFrame(q("SELECT * FROM fundamental WHERE data_version=?", (dv,)))
    fund["announce_date"] = fund["announce_date"].astype(str)
    fund_map = {s: g.sort_values("announce_date") for s, g in fund.groupby("symbol")}
    log("fund", len(fund), "maps", len(fund_map))

    val = pd.DataFrame(q(
        """SELECT symbol, trade_date, pe_ttm, pb_mrq, ps_ttm, turnover_rate,
                  market_cap FROM daily_valuation
           WHERE trade_date >= ? AND data_version = ?""", (START, dv)))
    for c in ("pe_ttm", "pb_mrq", "ps_ttm", "turnover_rate", "market_cap"):
        val[c] = pd.to_numeric(val[c], errors="coerce")
    val_map = {s: g for s, g in val.groupby("symbol")}
    log("val", len(val), "maps", len(val_map))

    log("== build contexts ==")
    sys.path.insert(0, "E:/ai-quant")
    from aiq.features.pipeline import (build_industry_momentum, build_industry_state,
                                       build_market_state, compute_features,
                                       compute_features_bulk, load_sentiment_by_date)

    class BoundedStore:
        """缺省 store.query：情绪三表加日期下界（唯一偏离生产代码处）。"""
        def query(self, sql, params=()):
            if "fund_flow_daily" in sql:
                sql = sql.replace("FROM fund_flow_daily ff",
                                  "FROM fund_flow_daily ff")
                sql = (sql.replace("LEFT JOIN daily_bar b",
                                   f"WHERE ff.trade_date >= '{START}' "
                                   "LEFT JOIN daily_bar b")
                       if "WHERE" not in sql else sql)
            return q(sql, params)

    # 直接复刻 load_sentiment_by_date 的三条 SQL，带上日期界
    def sentiment_bounded():
        ff = q("""SELECT ff.trade_date AS td, ff.symbol AS sym, ff.main_net AS mn,
                         ff.super_large_net AS sln, ff.large_net AS ln, b.amount AS amt
                  FROM fund_flow_daily ff
                  LEFT JOIN daily_bar b ON b.trade_date=ff.trade_date
                                       AND b.symbol=ff.symbol
                  WHERE ff.trade_date >= ?""", (START,))
        zt = q("""SELECT trade_date, symbol, change_pct, first_limit_time,
                         last_limit_time, open_times, limit_stat
                  FROM limit_up_pool WHERE trade_date >= ?""", (START,))
        lhb = q("""SELECT trade_date, symbol, net_buy, buy_amt, sell_amt
                   FROM lhb_record WHERE trade_date >= ?""", (START,))
        out = {}
        for row in ff:
            d, s = row["td"], row["sym"]
            rec = out.setdefault(d, {}).setdefault(s, {})
            rec["f_main_net"] = row["mn"]
            rec["f_super_large_net"] = row["sln"]
            rec["f_large_net"] = row["ln"]
            amt = row["amt"]
            try:
                if amt and float(amt) > 0:
                    rec["f_main_net_ratio"] = float(row["mn"]) / float(amt)
            except (TypeError, ValueError):
                pass
        for row in zt:
            d = row["trade_date"]
            sr = out.setdefault(d, {}).setdefault(row["symbol"], {})
            sr["f_is_zt"] = 1.0
            sr["f_zt_open_times"] = row["open_times"]
            if row["limit_stat"]:
                try:
                    sr["f_zt_cont"] = float(str(row["limit_stat"]).split("/")[0])
                except (ValueError, IndexError):
                    pass
        for row in lhb:
            d = row["trade_date"]
            sr = out.setdefault(d, {}).setdefault(row["symbol"], {})
            sr["f_lhb_net"] = row["net_buy"]
            sr["f_lhb_buy"] = row["buy_amt"]
        return out

    t0 = time.time(); sent = sentiment_bounded(); log(f"  [sentiment] {time.time()-t0:.1f}s",
                                                      len(sent), "dates")
    t0 = time.time()
    ms = build_market_state(idx, bars_by_symbol=bars_map, sentiment_by_date=sent)
    log(f"  [market_state] {time.time()-t0:.1f}s", len(ms))
    t0 = time.time(); imom = build_industry_momentum(bars_map, ind_map); log(f"  [ind_mom] {time.time()-t0:.1f}s", len(imom))
    ff_df = pd.DataFrame(q("SELECT trade_date, symbol, main_net, amount "
                           "FROM fund_flow_daily WHERE trade_date >= ?", (START,)))
    pv_df = pd.DataFrame(q("SELECT trade_date, symbol, pb_mrq FROM daily_valuation "
                           "WHERE pb_mrq IS NOT NULL"))
    cu_df = pd.DataFrame(q("SELECT trade_date, symbol, close FROM commodity_daily"))
    t0 = time.time()
    istate = build_industry_state(bars_map, ind_map, ff_df, pv_df, cu_df)
    log(f"  [ind_state] {time.time()-t0:.1f}s", len(istate))

    rng = np.random.default_rng(20261022)
    all_syms = sorted(s for s in bars_map if s != "000300")
    sample = sorted(rng.choice(all_syms, SAMPLE, replace=False).tolist())
    sbars = {s: bars_map[s] for s in sample}
    sfund = {s: fund_map[s] for s in sample if s in fund_map}
    sval = {s: val_map[s] for s in sample if s in val_map}

    t0 = time.time()
    bulk = compute_features_bulk(
        sbars, sfund, "audit", index_bars=idx, sentiment_by_date=sent,
        industry_map=ind_map, market_state_by_date=ms, snapshot=None,
        valuation_by_symbol=sval, industry_momentum_by_date=imom,
        industry_state_by_date=istate)
    log(f"  [bulk] {time.time()-t0:.1f}s rows={len(bulk)} cols={len(bulk.columns)}")

    from aiq.ml.lgb_model import dropna_cols
    fcols = [c for c in bulk.columns if c.startswith("f_") and c != "f_date"]
    cov = bulk[fcols].notna().mean()
    keep = set(dropna_cols(bulk))
    rep = pd.DataFrame({"col": fcols, "coverage": [float(cov[c]) for c in fcols]})
    rep["kept"] = rep.col.isin(keep)
    rep = rep.sort_values("coverage", ascending=False)
    rep.to_csv("E:/ai-quant/research/_audit_B/coverage_bulk.csv", index=False,
               encoding="utf-8-sig")
    log("\n=== 覆盖率分档 ===")
    for lo, hi in ((0.999, 1.01), (0.95, 0.999), (0.5, 0.95), (0.05, 0.5),
                   (0.0005, 0.05), (0.0, 0.0005)):
        sel = rep[(rep.coverage >= lo) & (rep.coverage < hi)]
        log(f"  [{lo:g},{hi:g}) : {len(sel):3d} 列  kept={int(sel.kept.sum())}")
    log("\n=== 被剔除列 ===")
    for _, r in rep[~rep.kept].iterrows():
        log(f"  {r.col:26s} cov={r.coverage:.6f}")
    log("\n=== f_mkt_* 覆盖率 ===")
    log(bulk[[c for c in bulk.columns if c.startswith("f_mkt_")]]
        .notna().mean().to_string())
    log("\n=== 行业/情绪/估值族 覆盖率 ===")
    for pref in ("f_ind_", "f_cu_", "f_main_net", "f_zt_", "f_lhb_",
                 "f_pe_ttm", "f_pb_mrq", "f_ps_ttm", "f_market_cap_log",
                 "f_turnover", "f_roe", "f_pe", "f_net_profit_yoy"):
        cols = [c for c in bulk.columns if c.startswith(pref)]
        if cols:
            log("  " + ", ".join(f"{c}={bulk[c].notna().mean():.4f}" for c in cols[:8]))

    # ---------- 逐点 vs 批量 ----------
    log("\n== 逐点 compute_features vs 批量 ==")

    class View:
        def __init__(self, up_to):
            self.up_to = pd.Timestamp(up_to)

        def _cut(self, df):
            if df.empty:
                return df
            d = self.up_to.date().isoformat()
            if self.up_to.time() < pd.Timestamp("15:00").time():
                return df[df["trade_date"] < d]
            return df[df["trade_date"] <= d]

        def snapshot(self):
            return pd.DataFrame()

        def bars_bulk_map(self, symbols, lookback_days=600):
            st = (self.up_to - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
            out = {}
            for s in symbols:
                b = bars_map.get(s)
                if b is None or b.empty:
                    continue
                bb = self._cut(b[b["trade_date"] >= st])
                if not bb.empty:
                    out[s] = bb
            return out

        def fundamentals_bulk_map(self, symbols):
            cut = self.up_to.date().isoformat()
            out = {}
            for s in symbols:
                f = fund_map.get(s)
                if f is None or f.empty:
                    continue
                g = f[f["announce_date"] <= cut]
                if not g.empty:
                    out[s] = g
            return out

        def market_index(self, sym):
            return self._cut(idx)

    up_to = pd.Timestamp(f"{ASOF} 15:00")
    t0 = time.time()
    live = compute_features(up_to, View(up_to), sample, "audit",
                            sentiment_by_date=sent, industry_map=ind_map,
                            market_state_by_date=ms, valuation_by_symbol=sval,
                            industry_momentum_by_date=imom,
                            industry_state_by_date=istate)
    log(f"  [single-point] {time.time()-t0:.1f}s rows={len(live)}")

    bd = bulk[bulk["date"] == ASOF].set_index("symbol")
    ld = live.set_index("symbol") if not live.empty else pd.DataFrame()
    common = sorted(set(bd.index) & set(ld.index)) if not ld.empty else []
    log("交集", len(common))
    rows = []
    for c in fcols:
        if c not in ld.columns:
            rows.append((c, np.nan, np.nan, "MISSING_IN_LIVE"))
            continue
        a = pd.to_numeric(bd.loc[common, c], errors="coerce")
        b = pd.to_numeric(ld.loc[common, c], errors="coerce")
        eq_ok = np.isclose(a, b, rtol=1e-5, atol=1e-7, equal_nan=True)
        rows.append((c, float(a.notna().mean()), float(b.notna().mean()),
                     f"diff={int((~eq_ok).sum())}/{len(common)}"
                     f" agree={(eq_ok.mean()):.4f} maxdiff="
                     f"{float((a-b).abs().max()) if a.notna().any() and b.notna().any() else float('nan'):.3g}"))
    eq = pd.DataFrame(rows, columns=["col", "cov_bulk", "cov_live", "verdict"])
    eq.to_csv("E:/ai-quant/research/_audit_B/equiv.csv", index=False,
              encoding="utf-8-sig")
    log("\n=== 不一致（agree<1）===")
    for _, r in eq[eq.verdict.str.contains("MISSING") |
                   (eq.verdict.str.extract(r"agree=([\d.]+)")[0].astype(float) < 1)].iterrows():
        log(f"  {r.col:26s} {r.verdict}  cov {r.cov_bulk:.3f}→{r.cov_live:.3f}")
    log(f"\n总列 {len(eq)}  一致 "
        f"{int((eq.verdict.str.extract(r'agree=([\d.]+)')[0].astype(float) >= 1).sum())}")
    log(f"\n总耗时 {time.time()-t_all:.0f}s")


if __name__ == "__main__":
    main()
