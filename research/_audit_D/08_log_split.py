# -*- coding: utf-8 -*-
"""D 审计：日志分 live / replay / 其它，配对每周期漏斗打点。"""
import re
from collections import Counter, defaultdict

LOG = r"E:\aiq-portable\data\logs\aiq.log"


def load():
    with open(LOG, "rb") as f:
        return f.read().decode("utf-8", errors="replace").splitlines()


RE_CYC = re.compile(r"\[(cyc_\d{8}_\d{6}_[0-9a-f]+|(?:\d{4}-\d{2}-\d{2})|replay_[0-9-]+)\]")
RE_REG = re.compile(r"\[(\S+)\] regime=(\w+) breadth=([\d.]+|-) position_frac=([\d.]+) "
                    r"max_positions=(\d+) trailing=([\d.]+)")
RE_CB = re.compile(r"\[(\S+)\] combine: ml_scores=(\d+) -> recs=(\d+) \(top_k=(\d+)\)")
RE_TR = re.compile(r"趋势过滤\(mode=(\w+)\): 候选 (\d+) -> 通过 (\d+) / 拦截 (\d+)")
RE_SK = re.compile(r"趋势过滤跳过：regime=(\S*) 全市场通过率 (\d+)%")
RE_CYC_LINE = re.compile(r"cycle.*?(cyc_\d{8}_\d{6}_[0-9a-f]+)")


def kind(cid):
    if cid.startswith("cyc_"):
        return "live"
    if re.match(r"\d{4}-\d{2}-\d{2}", cid):
        return "replay"
    return "other"


def main():
    ls = load()
    print("lines=%d" % len(ls))
    # 按周期归属（同一行内带 [cid] 的）
    stats = defaultdict(lambda: defaultdict(int))
    reg = defaultdict(Counter)
    breadth = defaultdict(list)
    tr_in = defaultdict(int)
    tr_out = defaultdict(int)
    skip = defaultdict(int)
    cb = defaultdict(list)
    cur = None
    for l in ls:
        m = RE_REG.search(l)
        if m:
            cur = m.group(1)
            k = kind(cur)
            stats[k]["regime_lines"] += 1
            reg[k][m.group(2)] += 1
            try:
                breadth[k].append(float(m.group(3)))
            except ValueError:
                pass
            stats[k]["pf_" + m.group(4)] += 1
            stats[k]["mp_" + m.group(5)] += 1
            continue
        m = RE_CB.search(l)
        if m:
            k = kind(m.group(1))
            cb[k].append((m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))))
            continue
        m = RE_TR.search(l)
        if m:
            k = kind(cur) if cur else "other"
            tr_in[k] += int(m.group(2))
            tr_out[k] += int(m.group(3))
            stats[k]["trend_applied"] += 1
            stats[k]["trend_mode_" + m.group(1)] += 1
            continue
        m = RE_SK.search(l)
        if m:
            k = kind(cur) if cur else "other"
            skip[k] += 1
            stats[k]["trend_skipped"] += 1
            continue
    for k in ("live", "replay", "other"):
        s = stats[k]
        if not s:
            continue
        print("\n===== %s =====" % k)
        for kk in sorted(s):
            print("  %-24s %d" % (kk, s[kk]))
        print("  regime:", dict(reg[k]))
        if breadth[k]:
            b = sorted(breadth[k])
            print("  breadth n=%d med=%.2f min=%.2f max=%.2f  <0.40:%d  <0.50:%d" % (
                len(b), b[len(b) // 2], b[0], b[-1],
                sum(1 for x in b if x < 0.40), sum(1 for x in b if x < 0.50)))
        if tr_in[k]:
            print("  趋势过滤应用: 候选 %d -> 通过 %d (%.1f%%)" % (
                tr_in[k], tr_out[k], 100 * tr_out[k] / tr_in[k]))
        print("  趋势过滤跳过: %d 次" % skip[k])
        if cb[k]:
            n = len(cb[k])
            tails = Counter(c[2] - c[3] for c in cb[k])
            print("  combine 打点 %d 次, ml_scores 与 recs 差分布: %s" % (n, dict(tails)))
            print("  top_k 分布:", Counter(c[3] for c in cb[k]))
            print("  样例:", cb[k][-3:])


if __name__ == "__main__":
    main()
