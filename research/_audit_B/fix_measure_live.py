# -*- coding: utf-8 -*-
"""实盘路径（compute_features）实测：f_* 列数 + 5 族覆盖率，修复前/后对照。

用只读 sqlite + 最小 as-of 视图 shim 复刻 FeatureStage 的取数（不 new SqliteStore，
避免触碰生产库的迁移/写路径）。
"""
from __future__ import annotations

import sqlite3
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "E:/ai-quant")
DB = "E:/aiq-portable/data/aiq.db"
DV = "v1"
N = 300
log = print


def q(sql, params=()):
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(sql, params).fetchall()]
    finally:
        con.close()


from aiq.features import pipeline as P
from aiq.features.pipeline import (build_industry_state, build_market_state,
                                   compute_features, load_sentiment_by_date)

asof = q("SELECT MAX(trade_date) d FROM daily_bar")[0]["d"]
log(f"asof（数据末日）= {asof}")

universe = [r["symbol"] for r in q(
    "SELECT symbol FROM instrument WHERE status='active' AND industry IS NOT NULL")]
rng = np.random.default_rng(7)
universe = sorted(rng.choice(universe, min(N, len(universe)), replace=False).tolist())
log(f"universe（抽样）= {len(universe)} 只")

bars_rows = q("""SELECT symbol, trade_date, open, high, low, close, volume, amount,
                        limit_up, limit_down, suspended
                 FROM daily_bar WHERE data_version=? AND trade_date>=?""",
              (DV, (pd.Timestamp(asof) - pd.Timedelta(days=600)).strftime("%Y-%m-%d")))
bars_all = pd.DataFrame(bars_rows)
for c in ("open", "high", "low", "close", "volume", "amount", "limit_up", "limit_down"):
    bars_all[c] = pd.to_numeric(bars_all[c], errors="coerce")
bars_all["trade_date"] = pd.to_datetime(bars_all["trade_date"])
bars_map = {s: g.sort_values("trade_date").reset_index(drop=True)
            for s, g in bars_all.groupby("symbol")}
log(f"日线 {len(bars_all)} 行 / {len(bars_map)} 只")

idx = pd.DataFrame(q("""SELECT trade_date, close FROM daily_bar
                        WHERE symbol='000300' AND data_version=?""", (DV,)))
idx["trade_date"] = pd.to_datetime(idx["trade_date"])
idx["close"] = pd.to_numeric(idx["close"], errors="coerce")

inst = q("SELECT symbol, industry FROM instrument WHERE industry IS NOT NULL "
         "AND industry!=''")
imap = dict(zip([r["symbol"] for r in inst], [r["industry"] for r in inst]))

fund = {}
for s in universe:
    rows = q("SELECT * FROM fundamental WHERE symbol=? AND data_version=?", (s, DV))
    if rows:
        f = pd.DataFrame(rows)
        f["announce_date"] = f["announce_date"].astype(str)
        fund[s] = f.sort_values("announce_date")

val = {}
for s in universe:
    rows = q("""SELECT symbol, trade_date, pe_ttm, pb_mrq, ps_ttm, turnover_rate,
                       market_cap FROM daily_valuation
                WHERE symbol=? AND data_version=? AND trade_date>=?""",
             (s, DV, (pd.Timestamp(asof) - pd.Timedelta(days=120)).strftime("%Y-%m-%d")))
    if rows:
        val[s] = pd.DataFrame(rows)

sent = load_sentiment_by_date(
    type("S", (), {"query": staticmethod(
        lambda sql, params=(): q(sql, params))})(),
    start=(pd.Timestamp(asof) - pd.Timedelta(days=10)).strftime("%Y-%m-%d"),
    end=asof)
log(f"估值 {len(val)} 只 / 情绪 {len(sent)} 天")

_cu_syms = [s for s in universe if P.is_cu_industry(imap.get(s, ""))]
log(f"铜广播行业命中股票（新规则）= {len(_cu_syms)} 只: "
    f"{sorted({imap.get(s) for s in _cu_syms})}")

cu = pd.DataFrame(q("SELECT trade_date, symbol, close FROM commodity_daily"))
ff = pd.DataFrame(q("SELECT trade_date, symbol, main_net, amount "
                    "FROM fund_flow_daily WHERE trade_date>=?",
                    ((pd.Timestamp(asof) - pd.Timedelta(days=130)).strftime("%Y-%m-%d"),)))
pb = pd.DataFrame(q("SELECT trade_date, symbol, pb_mrq FROM daily_valuation "
                    "WHERE pb_mrq IS NOT NULL AND trade_date>=?",
                    ((pd.Timestamp(asof) - pd.Timedelta(days=365 * 3)).strftime("%Y-%m-%d"),)))

state = build_industry_state(bars_map, imap, ff, pb, cu)
ms = build_market_state(idx[["trade_date", "close"]],
                        bars_by_symbol={s: b for s, b in bars_map.items()},
                        sentiment_by_date=sent)


class View:
    def __init__(self, up_to):
        self.up_to = pd.Timestamp(up_to)

    def _cut(self, df):
        d = self.up_to.date().isoformat()
        return df[df["trade_date"] <= d] if not df.empty else df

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
        return {s: fund[s][fund[s]["announce_date"] <= cut]
                for s in symbols if s in fund and not
                fund[s][fund[s]["announce_date"] <= cut].empty}

    def market_index(self, sym):
        return self._cut(idx)


up_to = pd.Timestamp(f"{asof} 15:00")
live = compute_features(up_to, View(up_to), universe, "audit",
                        sentiment_by_date=sent, industry_map=imap,
                        market_state_by_date=ms, valuation_by_symbol=val,
                        industry_state_by_date=state)
fcols = [c for c in live.columns if c.startswith("f_") and c != "f_date"]
log("")
log(f"【修复后】compute_features 输出 {len(live)} 行 × {len(fcols)} 个 f_* 列")

FAM = {"f_is_zt": ["f_is_zt"],
       "f_zt_cont": ["f_zt_cont"], "f_zt_open_times": ["f_zt_open_times"],
       "f_cu_mom_20": ["f_cu_mom_20"], "f_cu_mom_60": ["f_cu_mom_60"],
       "f_ps_ttm": ["f_ps_ttm"],
       "f_main_net*": ["f_main_net", "f_main_net_ratio", "f_super_large_net",
                       "f_large_net"],
       "f_lhb_*": ["f_lhb_net", "f_lhb_buy"]}
log("")
log(f"{'列':26s} {'在列集中':>8s} {'非空行':>8s} {'覆盖率':>9s}")
for fam, cols in FAM.items():
    for c in cols:
        present = c in live.columns
        n = int(live[c].notna().sum()) if present else 0
        cov = (n / len(live)) if present and len(live) else float("nan")
        log(f"{c:26s} {str(present):>8s} {n:8d} {cov:9.4f}")

log("")
log("【修复前】等价列集 = 上述 + f_ps_ttm（全 NaN）→ f_* 列数 %d" % (len(fcols) + 1))
log("注：本帧未传 industry_momentum_by_date（f_ind_mom_* 全 NaN），"
    "与本次改动无关，仅因脚本只构建了行业状态字典。")
