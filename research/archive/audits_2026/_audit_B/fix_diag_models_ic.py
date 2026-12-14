# -*- coding: utf-8 -*-
"""诊断：模型列集扫描（f_ps_ttm 到底怎么进来的）+ f_main_net*/f_lhb_net 的 IC 诊断。"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

DB = "E:/aiq-portable/data/aiq.db"
MODELS = Path("E:/aiq-portable/data/models")
sys.path.insert(0, "E:/ai-quant")
log = print

con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
con.row_factory = sqlite3.Row
rows = [dict(r) for r in con.execute(
    "SELECT model_version, kind, regime, profile, status, path, trained_at, train_end_date "
    "FROM model_registry ORDER BY trained_at DESC")]
log(f"model_registry 共 {len(rows)} 行；status 分布 "
    f"{pd.Series([r['status'] for r in rows]).value_counts().to_dict()}")

TARGET = ("f_ps_ttm", "f_is_zt", "f_zt_cont", "f_zt_open_times", "f_cu_mom_20",
          "f_cu_mom_60", "f_main_net", "f_lhb_net")
log("")
log("=== 扫描所有 artifact 的 cols，看目标列出现在哪些模型 ===")
hits = {t: [] for t in TARGET}
scanned = 0
for r in rows:
    p = Path(r["path"] or "")
    if not p.exists():
        p = MODELS / Path(r["path"] or "").name
    if not p.exists():
        continue
    try:
        art = joblib.load(p)
    except Exception as e:  # noqa: BLE001
        log(f"  ! 无法加载 {p.name}: {e}")
        continue
    if not isinstance(art, dict) or "cols" not in art:
        continue
    scanned += 1
    for t in TARGET:
        if t in art["cols"]:
            hits[t].append(r["model_version"])
log(f"  成功扫描 {scanned} 个 artifact")
for t in TARGET:
    v = hits[t]
    log(f"  {t:16s} 出现于 {len(v)} 个模型: {v[:4]}{' ...' if len(v) > 4 else ''}")
con.close()

# ---------------- IC 诊断 ----------------
log("")
log("=" * 78)
log("f_main_net* / f_lhb_net 的信息量诊断（近 120 交易日，逐日截面 rank IC vs 20 日前向收益）")
log("=" * 78)
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)


def q(sql, params=()):
    con.row_factory = sqlite3.Row
    return pd.DataFrame([dict(r) for r in con.execute(sql, params).fetchall()])


end = q("SELECT MAX(trade_date) d FROM daily_bar")["d"].iloc[0]
lo = (pd.Timestamp(end) - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
bars = q("""SELECT symbol, trade_date, close FROM daily_bar
            WHERE data_version='v1' AND trade_date>=? AND trade_date<=?""", (lo, end))
for c in ("close",):
    bars[c] = pd.to_numeric(bars[c], errors="coerce")
piv = bars.pivot(index="trade_date", columns="symbol", values="close").sort_index()
fwd = piv.shift(-21) / piv.shift(-1) - 1.0          # T+1 开→T+1+h 收 的近似（收盘口径）
fwd = fwd.stack().rename("ret_fwd").reset_index()
fwd.columns = ["date", "symbol", "ret_fwd"]

ff = q("""SELECT ff.trade_date, ff.symbol, ff.main_net, ff.super_large_net, ff.large_net,
                 b.amount
          FROM fund_flow_daily ff
          LEFT JOIN daily_bar b ON b.trade_date=ff.trade_date AND b.symbol=ff.symbol
          WHERE ff.trade_date>=?""", (lo,))
for c in ("main_net", "super_large_net", "large_net", "amount"):
    ff[c] = pd.to_numeric(ff[c], errors="coerce")
ff["ratio"] = np.where(ff["amount"] > 0, ff["main_net"] / ff["amount"], np.nan)
lhb = q("SELECT trade_date, symbol, net_buy, buy_amt FROM lhb_record WHERE trade_date>=?",
        (lo,))
lhb["lhb_ratio"] = np.where(
    pd.to_numeric(lhb["buy_amt"], errors="coerce") > 0,
    pd.to_numeric(lhb["net_buy"], errors="coerce")
    / pd.to_numeric(lhb["buy_amt"], errors="coerce"), np.nan)

ff = ff.rename(columns={"trade_date": "date"})
lhb = lhb.rename(columns={"trade_date": "date"})


def ic_report(df, name, col, min_n=200):
    d = df[["date", "symbol", col]].merge(fwd, on=["date", "symbol"], how="inner")
    d = d[d[col].notna() & d["ret_fwd"].notna()]
    if d.empty:
        log(f"  {name:22s} 无可用样本"); return
    per = d.groupby("date").apply(
        lambda g: g[col].rank().corr(g["ret_fwd"].rank()) if len(g) >= min_n else np.nan,
        include_groups=False).dropna()
    if per.empty:
        log(f"  {name:22s} 每日样本 <{min_n}，无法算逐日 IC（单日最大 {d.groupby('date').size().max()}）")
        return
    log(f"  {name:22s} 样本 {len(d):7d} 有IC天数 {len(per):4d}  "
        f"IC均值={per.mean():+.4f}  ICIR={per.mean()/per.std() if per.std() else 0:+.3f}  "
        f"胜率={float((per > 0).mean()):.1%}")


log("")
ic_report(ff, "f_main_net", "main_net")
ic_report(ff, "f_main_net_ratio", "ratio")
ic_report(ff, "f_super_large_net", "super_large_net")
ic_report(ff, "f_large_net", "large_net")
ic_report(lhb, "f_lhb_net", "net_buy", min_n=5)
ic_report(lhb, "f_lhb_ratio(=net/buy)", "lhb_ratio", min_n=5)

log("")
log("=== f_main_net_ratio 的分布（近 120 日，检查是否被极端值主导/是否可比）===")
r = ff["ratio"].dropna()
log(f"  n={len(r)}  mean={r.mean():.5f} std={r.std():.5f} "
    f"p1={r.quantile(.01):.4f} p50={r.quantile(.5):.5f} p99={r.quantile(.99):.4f} "
    f"min={r.min():.3f} max={r.max():.3f}")
log(f"  |ratio|>1 的行数 = {int((r.abs() > 1).sum())}（占比 {float((r.abs()>1).mean()):.3%}）"
    f"  ← main_net/amount 的绝对值超过 1 说明量纲/口径异常")
log("")
log("=== f_main_net 绝对值 vs 成交额的相关（判断是否只是规模代理）===")
m = ff[["main_net", "amount"]].dropna()
log(f"  corr(log|main_net|, log(amount)) = "
    f"{np.corrcoef(np.log(m.main_net.abs().clip(lower=1)), np.log(m.amount.clip(lower=1)))[0,1]:.3f}"
    f"   n={len(m)}")
con.close()
