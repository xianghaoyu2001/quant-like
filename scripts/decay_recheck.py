# -*- coding: utf-8 -*-
"""把 factor_decay.py 的输出按 **|IC| 变化**重新判定衰减/增强。

## 为什么需要这个二次分析

`factor_decay.py` 用**带符号的 ΔIC** 判定趋势。这对 |IC| 为负的因子是错的：

    f_ret_120  IC -0.0556 → -0.0680    Δ = -0.0124  → 脚本标"衰减"
    但 |IC| 从 0.0556 升到 0.0680     → 其实是**反转效应在增强**

正确口径：可预测性看 |IC|。同时标记**符号翻转**（正 IC 变负，或反之）——
那是最强的"失效"信号。
"""
import json
import os
import sys

path = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/decay_star.json")
d = json.load(open(path, encoding="utf-8"))
rows = d["factors"]
for r in rows:
    r["abs_early"] = abs(r["ic_early"])
    r["abs_late"] = abs(r["ic_late"])
    r["d_abs"] = r["abs_late"] - r["abs_early"]
    r["flip"] = (r["ic_early"] > 0.002) and (r["ic_late"] < -0.002) or \
                (r["ic_early"] < -0.002) and (r["ic_late"] > 0.002)

dec = sorted([r for r in rows if r["d_abs"] < -0.004], key=lambda r: r["d_abs"])
inc = sorted([r for r in rows if r["d_abs"] > 0.004], key=lambda r: -r["d_abs"])

print(f"轨={d.get('profile')}  共 {len(rows)} 个因子  "
      f"区间={len(d.get('periods', []))} 个半年度")
print(f"按 |IC| 口径：真衰减 {len(dec)} 个 / 真增强 {len(inc)} 个\n")

hdr = f"{'factor':26s}{'|IC|early':>11s}{'|IC|late':>10s}{'d|IC|':>9s}{'flip':>6s}"
print("=== 可预测性真正变弱 Top 12 ===")
print(hdr)
for r in dec[:12]:
    print(f"{r['factor']:26s}{r['abs_early']:11.4f}{r['abs_late']:10.4f}"
          f"{r['d_abs']:+9.4f}{'  YES' if r['flip'] else '':>6s}")

print("\n=== 可预测性真正增强 Top 12 ===")
print(hdr)
for r in inc[:12]:
    print(f"{r['factor']:26s}{r['abs_early']:11.4f}{r['abs_late']:10.4f}"
          f"{r['d_abs']:+9.4f}{'  YES' if r['flip'] else '':>6s}")

print("\n=== 重点因子 ===")
focus = ("f_industry_code", "f_net_profit_yoy", "f_roe", "f_revenue_yoy",
         "f_dividend_yield", "f_market_cap_log", "f_turnover")
for r in rows:
    if r["factor"] in focus:
        print(f"  {r['factor']:22s} all={r['ic_all']:+.4f} "
              f"early={r['ic_early']:+.4f} late={r['ic_late']:+.4f} "
              f"d|IC|={r['d_abs']:+.4f}")
