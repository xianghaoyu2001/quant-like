# -*- coding: utf-8 -*-
"""D 审计：生产日志解析（GBK/UTF-8 兼容）——漏斗打点实测。"""
import io
import os
import re
from collections import Counter, defaultdict

LOG = r"E:\aiq-portable\data\logs\aiq.log"


def lines():
    with open(LOG, "rb") as f:
        raw = f.read()
    for enc in ("utf-8", "gbk", "gb18030"):
        try:
            txt = raw.decode(enc, errors="strict")
            print("decoded as", enc, "bytes=%d" % len(raw))
            return txt.splitlines()
        except UnicodeDecodeError:
            continue
    txt = raw.decode("gb18030", errors="replace")
    print("decoded as gb18030(replace) bytes=%d" % len(raw))
    return txt.splitlines()


def main():
    ls = lines()
    print("log lines=%d" % len(ls))
    if ls:
        print("first:", ls[0][:160])
        print("last :", ls[-1][:160])

    pats = {
        "combine": re.compile(r"combine: ml_scores=(\d+) -> recs=(\d+)"),
        "trend": re.compile(r"趋势过滤\(mode=(\w+)\): 候选 (\d+) -> 通过 (\d+) / 拦截 (\d+)"),
        "badnews": re.compile(r"利空硬过滤: 拦截 (\d+) 只候选"),
        "regime": re.compile(r"regime=(\w+) breadth=([\d.]+|- ) position_frac=([\d.]+) max_positions=(\d+)"),
        "recs": re.compile(r"recs=(\d+)"),
        "skip_trend": re.compile(r"趋势过滤跳过.*?通过率 (\d+)%"),
    }
    hits = defaultdict(list)
    for l in ls:
        for k, p in pats.items():
            m = p.search(l)
            if m:
                hits[k].append((l[:19], m.groups()))
    for k in ("combine", "trend", "badnews", "skip_trend", "regime"):
        v = hits[k]
        print("\n-- %s: %d 条 --" % (k, len(v)))
        for t, g in v[-10:]:
            print("   ", t, g)
    # combine 统计
    cb = hits["combine"]
    if cb:
        ml = [int(g[0]) for _, g in cb]
        rc = [int(g[1]) for _, g in cb]
        print("\ncombine: n=%d ml_scores 中位=%d recs 中位=%d min=%d max=%d" % (
            len(cb), sorted(ml)[len(ml) // 2], sorted(rc)[len(rc) // 2], min(rc), max(rc)))
    tr = hits["trend"]
    if tr:
        tot_in = sum(int(g[1]) for _, g in tr)
        tot_out = sum(int(g[2]) for _, g in tr)
        print("趋势过滤: n=%d 候选合计=%d 通过=%d (%.1f%%) 拦截=%d" % (
            len(tr), tot_in, tot_out, 100 * tot_out / tot_in if tot_in else 0,
            sum(int(g[3]) for _, g in tr)))
        print("   mode 分布:", Counter(g[0] for _, g in tr))
    sk = hits["skip_trend"]
    if sk:
        print("趋势过滤跳过次数=%d 通过率样本=%s" % (
            len(sk), [int(g[0]) for _, g in sk][-15:]))
    rg = hits["regime"]
    if rg:
        print("\nregime 分布:", Counter(g[0] for _, g in rg))
        print("position_frac 分布:", Counter(g[2] for _, g in rg))
        print("max_positions 分布:", Counter(g[3] for _, g in rg))
        br = [float(g[1]) for _, g in rg if g[1] not in ("- ", "-")]
        if br:
            print("breadth: n=%d <0.4 的 %d 次, <0.5 的 %d 次, 中位=%.2f" % (
                len(br), sum(1 for x in br if x < 0.4),
                sum(1 for x in br if x < 0.5), sorted(br)[len(br) // 2]))

    # 其他关键行
    print("\n== 其它关键日志 ==")
    for kw in ("持仓替换", "持仓数已达上限", "低宽度", "科创板候选", "择时空仓门",
               "LLM 高确信", "已持仓，不加仓", "24h 内卖出过", "弱市极端超跌"):
        n = sum(1 for l in ls if kw in l)
        print("  %-12s %5d" % (kw, n))


if __name__ == "__main__":
    main()
