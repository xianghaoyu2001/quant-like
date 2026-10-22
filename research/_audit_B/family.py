# -*- coding: utf-8 -*-
"""审计用：把 119 个 f_* 按族归类，输出 markdown 表格骨架（供报告手写补全）。"""
from __future__ import annotations

import joblib
import pandas as pd

cov = pd.read_csv("E:/aiq-portable/../ai-quant/research/_audit_B/coverage_bulk.csv"
                  if False else "E:/ai-quant/research/_audit_B/coverage_bulk.csv")
art = joblib.load("E:/aiq-portable/data/models/lgb_lgb_20260910_202625.joblib")
model_cols = set(art["cols"])

FAM = [
    ("A 技术-动量", ("f_ret_", "f_momentum_20_60", "f_mom_20_5", "f_mom_accel",
                  "f_mom_stability")),
    ("B 技术-K线形态", ("f_kmid", "f_klen", "f_kup", "f_klow", "f_ksft")),
    ("C 技术-量能/流动性", ("f_amt_z", "f_amihud", "f_volume_ratio", "f_vol_ratio",
                      "f_volprice", "f_vol_z", "f_vol_roc", "f_obv")),
    ("D 技术-波动/分布", ("f_vol_change", "f_downside_vol", "f_vol_skew",
                    "f_volatility_", "f_logvol_", "f_skew_", "f_kurt_")),
    ("E 技术-位置/区间", ("f_rsv_", "f_dist_high", "f_dist_low", "f_high_20d",
                    "f_low_20d", "f_range_pos", "f_boll", "f_ma5_dist",
                    "f_ma20_dist", "f_ma60_dist", "f_atr")),
    ("F 技术-跳空/涨跌停/突破", ("f_gap", "f_limit", "f_kbar5", "f_long_lower_shadow",
                          "f_breakout")),
    ("G 技术-指标", ("f_rsi_14", "f_macd", "f_stoch")),
    ("H 基本面(公告日对齐)", ("f_pe", "f_pb", "f_roe", "f_net_profit_yoy",
                        "f_revenue_yoy", "f_dividend_yield", "f_market_cap")),
    ("I 指数相对", ("f_rel_ret",)),
    ("J 板块指示", ("f_is_688", "f_is_300")),
    ("K 行业编码", ("f_industry_code",)),
    ("L 行业动量", ("f_ind_mom_",)),
    ("M 行业状态", ("f_ind_flow", "f_ind_newhigh", "f_ind_rsi14", "f_ind_pb_pct",
                 "f_cu_mom")),
    ("N 市场状态", ("f_mkt_",)),
    ("O 快照(盘中)", ("f_change_pct_today", "f_turnover_today")),
    ("P 逐日估值", ("f_pe_ttm", "f_pb_mrq", "f_ps_ttm", "f_turnover",
                 "f_market_cap_log")),
    ("Q 资金流/情绪快照", ("f_main_net", "f_super_large_net", "f_large_net",
                       "f_is_zt", "f_zt_", "f_lhb_")),
]

rows = []
used = set()
for fam, prefixes in FAM:
    for _, r in cov.iterrows():
        if r.col in used:
            continue
        if any(str(r.col).startswith(p) for p in prefixes):
            used.add(r.col)
            rows.append((fam, r.col, r.coverage, r.col in model_cols))
left = [c for c in cov.col if c not in used]
print("未归类:", left)
df = pd.DataFrame(rows, columns=["fam", "col", "coverage", "in_model"])
df.to_csv("E:/ai-quant/research/_audit_B/fam.csv", index=False,
          encoding="utf-8-sig")
for fam, g in df.groupby("fam", sort=False):
    print(f"\n### {fam}  ({len(g)} 列, 入模 {int(g.in_model.sum())})")
    for _, r in g.iterrows():
        print(f"| {r.col} | {r.coverage:.4f} | {'Y' if r.in_model else '-'} |")
print("\n总列", len(df), " 入模", int(df.in_model.sum()))
print("入模但不在本次生成的列:",
      sorted(model_cols - set(df.col)))
