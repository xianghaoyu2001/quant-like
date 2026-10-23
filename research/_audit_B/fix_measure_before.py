# -*- coding: utf-8 -*-
"""修复前实测：5 族死特征的真实覆盖率（按 dropna_cols 会看到的口径）。

口径说明
--------
`dropna_cols(train_df)` 的覆盖率 = 该列非空行数 / 训练帧行数，而训练帧 =
特征缓存切片（= 每个 symbol 的日线去掉前 60 行）∩ 训练窗口 ∩ 有标签 ∩
ST 已剔 ∩ 行数≥train_min_bars ∩ 分轨 boards。

这里用 **日线口径** 逼近分母（误差 <2%：只差标签尾部 h+1 天与被 ST 剔除的行），
并对分轨分别算。分子用真实表连接（limit_up_pool / fund_flow / lhb）。
"""
from __future__ import annotations

import sqlite3
import sys

import pandas as pd

DB = "E:/aiq-portable/data/aiq.db"
DV = "v1"
YEARS = 5
MIN_BARS = 1200

STAR = ("688", "689")
MAIN = ("600", "601", "603", "605", "000", "001", "002", "003", "300", "301", "302")

con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)


def q(sql, params=()):
    con.row_factory = sqlite3.Row
    return pd.DataFrame([dict(r) for r in con.execute(sql, params).fetchall()])


def log(*a):
    print(*a, flush=True)


end = q("SELECT MAX(trade_date) d FROM daily_bar")["d"].iloc[0]
start = (pd.Timestamp(end) - pd.Timedelta(days=365 * YEARS + 30)).strftime("%Y-%m-%d")
log(f"训练窗口 {start} ~ {end}（train_years={YEARS}）")

bars = q("""SELECT symbol, trade_date FROM daily_bar
            WHERE data_version=? AND trade_date>=? AND trade_date<=?""",
         (DV, start, end))
log("daily_bar 行数", len(bars))

cnt = bars.groupby("symbol").size()
valid = cnt[cnt >= 100].index                      # _bars_from_store 门槛
long_ok = cnt[cnt >= MIN_BARS].index               # train_min_bars
log(f"symbols: 有日线 {cnt.size}, ≥100 根 {len(valid)}, ≥{MIN_BARS} 根 {len(long_ok)}")

# 特征帧行数 ≈ Σ max(0, n_bar - 60)（technical.features_bulk 的 iloc[60:]）
feat_rows = (cnt[long_ok] - 60).clip(lower=0)
log("逼近的特征帧总行数", int(feat_rows.sum()))

tracks = {"star": STAR, "main": MAIN}
rows_of = {}
for name, boards in tracks.items():
    syms = [s for s in long_ok if str(s)[:3] in boards]
    rows_of[name] = int(feat_rows.reindex(syms).fillna(0).sum())
    log(f"  {name}: symbols={len(syms)}  特征帧行数≈{rows_of[name]}")

# ---------- 各表在窗口内的真实取值 ----------
zt = q("SELECT trade_date, symbol FROM limit_up_pool WHERE trade_date>=? AND trade_date<=?",
       (start, end))
zt = zt[zt.symbol.isin(set(long_ok))]
lhb = q("SELECT trade_date, symbol FROM lhb_record WHERE trade_date>=? AND trade_date<=?",
        (start, end))
lhb = lhb[lhb.symbol.isin(set(long_ok))]
ff = q("""SELECT trade_date, symbol, main_net, super_large_net, large_net
          FROM fund_flow_daily WHERE trade_date>=? AND trade_date<=?""", (start, end))
ff = ff[ff.symbol.isin(set(long_ok))]

log("")
log("=== 各事件族在训练窗口内的行数 / 覆盖率（按轨道）===")
for name, boards in tracks.items():
    m = lambda s: s[s.symbol.str[:3].isin(boards)]
    n = rows_of[name]
    log(f"[{name}] 帧行数≈{n}")
    for lbl, df_, cols in (
            ("f_is_zt / f_zt_open_times / f_zt_cont", m(zt), 1),
            ("f_lhb_net / f_lhb_buy", m(lhb), 1),
            ("f_main_net / f_super_large_net / f_large_net", m(ff), 1),
            ("f_main_net_ratio", m(ff[ff.main_net.notna()]), 1),
    ):
        cov = len(df_) / n if n else 0
        log(f"   {lbl:46s} rows={len(df_):6d}  cov={cov:.6f}  "
            f"（门槛 0.0003 → {'过' if cov >= 0.0003 else '不过'}；"
            f"门槛 0.0005 → {'过' if cov >= 0.0005 else '不过'}）")

# ---------- f_main_net* / f_lhb_net 的"无信息"诊断 ----------
log("")
log("=== 诊断：f_main_net* 近 60 个交易日的分布（是否全 0 / 全 NaN）===")
last60 = sorted(q("SELECT DISTINCT trade_date d FROM daily_bar ORDER BY d DESC LIMIT 60")["d"])
ff60 = q("""SELECT trade_date, symbol, main_net, super_large_net, large_net
            FROM fund_flow_daily WHERE trade_date>=? AND trade_date<=?""",
         (last60[0], last60[-1]))
log(f"  近 60 交易日（{last60[0]} ~ {last60[-1]}）fund_flow 行数 {len(ff60)}")
for c in ("main_net", "super_large_net", "large_net"):
    s = pd.to_numeric(ff60[c], errors="coerce")
    log(f"    {c:18s} nonnull={s.notna().sum():6d}  zeros={int((s == 0).sum()):6d}  "
        f"nan={s.isna().sum():6d}  mean={s.mean():.4g}  std={s.std():.4g}  "
        f"min={s.min():.4g} max={s.max():.4g}")

log("")
log("=== 诊断：f_lhb_net 近 60 交易日 ===")
l60 = q("""SELECT trade_date, symbol, net_buy, buy_amt FROM lhb_record
           WHERE trade_date>=? AND trade_date<=?""", (last60[0], last60[-1]))
log(f"  行数 {len(l60)}")
for c in ("net_buy", "buy_amt"):
    s = pd.to_numeric(l60[c], errors="coerce")
    log(f"    {c:10s} nonnull={s.notna().sum():5d} zeros={int((s == 0).sum()):5d} "
        f"mean={s.mean():.4g} std={s.std():.4g}")

# ---------- f_cu_mom：行业名命中的覆盖率（现状 vs 候选映射）----------
log("")
log("=== f_cu_mom_* 覆盖率：现状硬编码名 vs 候选映射 ===")
inst = q("SELECT symbol FROM instrument WHERE status='active'")
syms = [s for s in inst.symbol if s in set(long_ok)]
ind = q("SELECT symbol, industry FROM instrument WHERE industry IS NOT NULL AND industry!=''")
imap = dict(zip(ind.symbol, ind.industry))
tot = len(syms)
log(f"  分母（≥{MIN_BARS} 根的 active 股票数）= {tot}")

CUR = ("有色金属", "工业金属", "能源金属", "小金属", "有色冶炼", "金属新材料")
KW = ("有色", "金属", "铜", "铝", "钼", "锂", "稀土", "钨", "镍", "钴", "锡", "铅", "锌")


def cov_of(pred, label):
    hit = [s for s in syms if pred(imap.get(s, ""))]
    from collections import Counter
    c = Counter(imap.get(s, "") for s in hit)
    log(f"  {label}: {len(hit)}/{tot} = {len(hit)/tot:.4f}  行业明细={dict(c.most_common(12))}")
    return len(hit) / tot


cov_of(lambda n: n in CUR, "现状（硬编码 6 名）")
cov_of(lambda n: any(k in n for k in ("有色", "金属")), "子串(有色|金属)")
cov_of(lambda n: any(k in n for k in KW), "子串(有色/金属/铜/铝/钼/锂/稀土/钨/镍/钴/锡/铅/锌)")

log("")
log("=== 全库 industry 名称（232 个，供映射设计）===")
inds = sorted(set(imap.values()))
log(f"{len(inds)} 个: {inds}")

# ---------- f_ps_ttm ----------
log("")
log("=== f_ps_ttm：daily_valuation 全表非空计数 ===")
r = q("""SELECT COUNT(*) n, COUNT(ps_ttm) ps, COUNT(pe_ttm) pe, COUNT(pb_mrq) pb,
                MIN(trade_date) mn, MAX(trade_date) mx FROM daily_valuation""")
log("  ", r.to_dict("records"))
r2 = q("SELECT COUNT(*) n FROM daily_valuation WHERE ps_ttm IS NOT NULL")
log("  含窗口的全表 ps_ttm 非空行数:", int(r2["n"].iloc[0]))
con.close()
