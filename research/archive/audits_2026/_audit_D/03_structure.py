# -*- coding: utf-8 -*-
"""D 审计：结构性矛盾量化（资金效率 / 持仓数 / 分池归一化 / top-K 饱和）。"""
import sqlite3
import json
import numpy as np
from collections import Counter, defaultdict

DB = "file:E:/aiq-portable/data/aiq.db?mode=ro"


def conn():
    c = sqlite3.connect(DB, uri=True, timeout=60)
    c.row_factory = sqlite3.Row
    return c


def sec(t):
    print("\n" + "=" * 78 + "\n== " + t + "\n" + "=" * 78)


def main():
    c = conn()
    sec("1. 模拟盘账户 / 持仓（资金效率）")
    acc = c.execute("SELECT * FROM paper_account").fetchone()
    print("paper_account:", dict(acc))
    pos = c.execute("SELECT * FROM paper_position ORDER BY symbol").fetchall()
    pe = pdict = {}
    tot_mv = 0.0
    print("%-9s %7s %7s %9s %9s %12s %10s %s" % (
        "symbol", "qty", "avail", "avg_cost", "last", "mv", "realized", "buy_date/peak"))
    for p in pos:
        mv = p["qty"] * (p["last_price"] or p["avg_cost"] or 0)
        tot_mv += mv
        print("%-9s %7d %7d %9.3f %9.3f %12.2f %10.2f %s / %s" % (
            p["symbol"], p["qty"], p["available_qty"], p["avg_cost"],
            p["last_price"] or 0, mv, p["realized_pnl"],
            p["buy_date"], p["peak_price"]))
    cash = acc["cash"]
    print("\n现金 = %.2f  持仓市值(qty*last) = %.2f  合计 = %.2f" % (cash, tot_mv, cash + tot_mv))
    print("仓位占比 = %.1f%%  现金占比 = %.1f%%" % (
        100 * tot_mv / (cash + tot_mv), 100 * cash / (cash + tot_mv)))
    print("设计名义仓位: max_positions(8) x position_frac(0.05) = 40%%；"
          "top_k(5) x 0.05 = 25%%")
    print("单只仓位占比:", [round(100 * (p["qty"] * (p["last_price"] or p["avg_cost"])) /
                                  (cash + tot_mv), 2) for p in pos])

    sec("2. paper_equity 曲线自洽性（214 条）")
    eq = c.execute("SELECT ts, cash, market_value, total_asset FROM paper_equity "
                   "ORDER BY ts").fetchall()
    print("rows=%d  首:%s  末:%s" % (len(eq), eq[0]["ts"], eq[-1]["ts"]))
    bad = [r for r in eq if abs((r["cash"] + r["market_value"]) - r["total_asset"]) > 1e-3]
    print("cash+mv != total_asset 的行: %d" % len(bad))
    for r in bad[:5]:
        print("   ", dict(r))
    ta = np.array([r["total_asset"] for r in eq], dtype=float)
    print("total_asset: min=%.2f max=%.2f 首=%.2f 末=%.2f 变动=%+.2f%%" % (
        ta.min(), ta.max(), ta[0], ta[-1], 100 * (ta[-1] / ta[0] - 1)))
    peak = np.maximum.accumulate(ta)
    dd = ta / peak - 1
    print("曲线最大回撤 = %.2f%%（%s）" % (100 * dd.min(), eq[int(np.argmin(dd))]["ts"]))
    # 每日 last 行
    byday = {}
    for r in eq:
        byday[str(r["ts"])[:10]] = r
    print("不同日期数 = %d（214 行膨胀到 %d 天 -> 同日多行）" % (len(byday), len(eq)))
    days = sorted(byday)
    prev = None
    print("逐日 total_asset（末 12 天）:")
    for d in days[-12:]:
        r = byday[d]
        print("   %s total=%12.2f cash=%12.2f mv=%12.2f" % (
            d, r["total_asset"], r["cash"], r["market_value"]))
    # 同日多行冲突检查
    cnt = Counter(str(r["ts"])[:10] for r in eq)
    multi = {k: v for k, v in cnt.items() if v > 1}
    print("同一天多行的天数: %d（例: %s）" % (
        len(multi), list(multi.items())[:5]))

    sec("3. raw_score 饱和（top-K 选择的判别力）")
    rows = c.execute(
        "SELECT cycle_id, symbol, raw_score, final_score, action, reasons FROM signal "
        "WHERE reasons LIKE '%ML 排名前 K%'").fetchall()
    raw = np.array([r["raw_score"] for r in rows if r["raw_score"] is not None])
    print("候选 raw_score: n=%d min=%.4f p25=%.4f med=%.4f max=%.4f" % (
        len(raw), raw.min(), np.percentile(raw, 25), np.median(raw), raw.max()))
    fin = np.array([r["final_score"] for r in rows if r["final_score"] is not None])
    uq, ucnt = np.unique(np.round(fin, 6), return_counts=True)
    print("候选 final_score 取值（前 15 个）:",
          list(zip([round(float(u), 4) for u in uq[:15]], ucnt[:15].tolist())))
    print("final_score 唯一值个数 = %d / %d 行" % (len(uq), len(fin)))
    # 每周期全市场 raw_score 分布（用于量化 top-K 边界附近有多少并列）
    last_cyc = c.execute("SELECT cycle_id FROM cycle_log ORDER BY ts DESC LIMIT 1").fetchone()[0]
    allr = c.execute("SELECT raw_score FROM signal WHERE cycle_id=?", (last_cyc,)).fetchall()
    a = np.array([r["raw_score"] for r in allr if r["raw_score"] is not None])
    a.sort()
    print("\n周期 %s 全市场 n=%d: max=%.6f p99=%.6f p95=%.6f med=%.6f" % (
        last_cyc[-20:], len(a), a[-1], np.percentile(a, 99), np.percentile(a, 95),
        np.median(a)))
    for thr in (0.99, 0.995, 0.999):
        print("   raw>=%.3f 的股票数 = %d" % (thr, int((a >= thr).sum())))
    print("   第 1 名 - 第 5 名 = %.6f ; 第 5 名 - 第 20 名 = %.6f" % (
        a[-1] - a[-5], a[-5] - a[-20]))

    sec("4. 分池归一化（board_pool_normalize）实证")
    # 重放 combine 的池内归一化：用最近周期全市场 raw_score 复算 board 池
    boards = {}
    syms = [r["symbol"] for r in
            c.execute("SELECT symbol FROM signal WHERE cycle_id=?", (last_cyc,)).fetchall()]
    sc = {r["symbol"]: r["raw_score"] for r in
          c.execute("SELECT symbol, raw_score FROM signal WHERE cycle_id=?",
                    (last_cyc,)).fetchall() if r["raw_score"] is not None}

    def bd(s):
        return "688" if s[:3] in ("688", "689") else ("300" if s[:3] in ("300", "301", "302") else "main")
    cnt = Counter(bd(s) for s in sc)
    print("全市场分池股票数:", dict(cnt))
    hold = {p["symbol"]: bd(p["symbol"]) for p in pos}
    print("持仓分池:", dict(Counter(hold.values())))
    res = []
    for b in ("main", "300", "688"):
        sub = {s: v for s, v in sc.items() if bd(s) == b}
        ranked = sorted(sub, key=lambda s: sub[s], reverse=True)
        nh = sum(1 for s in hold if hold[s] == b)
        pool = ranked[:5] + [s for s in hold if hold[s] == b]
        n = len(pool)
        for rank_i, s in enumerate(ranked[:5]):
            res.append((b, s, sub[s], (rank_i + 1), n, (n - 1 - rank_i + (1)) / n))
    print("\n各板块前 5（pool = 板块top5 + 该板块持仓）→ 归一化分 = (below+(eq+1)/2)/pool_size")
    print("%-6s %-9s %10s %6s %6s %10s" % ("board", "symbol", "raw", "rank", "pool", "norm"))
    for b, s, v, rk, n, nm in res:
        print("%-6s %-9s %10.6f %6d %6d %10.4f" % (b, s, v, rk, n, nm))
    allnorm = sorted(res, key=lambda x: -x[5])
    print("\n跨池排序（combine 取前 5）:")
    for i, (b, s, v, rk, n, nm) in enumerate(allnorm[:8]):
        print("  #%d %-6s %-9s raw=%.6f norm=%.4f%s" % (
            i + 1, b, s, v, nm, "  <- top5" if i < 5 else ""))
    print("\n结论证据：三个板块第一名并列 norm=1.0（占满 3/5 名额）；"
          "第 4/5 名由「板块内第 2 名 / 该板块 pool 大小」决定，"
          "而 pool 大小 = 5 + 该板块持仓数。")

    sec("5. top-K 中已持仓比例（L2 杀手）")
    cyc = c.execute("SELECT cycle_id, ts FROM cycle_log ORDER BY ts").fetchall()
    hold_now = set(p["symbol"] for p in pos)
    early, late = [], []
    for i, cid in enumerate(cyc):
        rs = c.execute("SELECT symbol, reasons FROM signal WHERE cycle_id=? "
                       "AND reasons LIKE '%ML 排名前 K%'", (cid["cycle_id"],)).fetchall()
        if not rs:
            continue
        nh = sum(1 for r in rs if "已持仓，不加仓" in (r["reasons"] or ""))
        (early if i < len(cyc) / 2 else late).append((len(rs), nh))
    for name, arr in (("前半段周期", early), ("后半段周期", late)):
        if not arr:
            continue
        tc = sum(a for a, _ in arr)
        th = sum(b for _, b in arr)
        print("%s: 周期 %d，候选 %d，其中已持仓 %d（%.1f%%）" % (
            name, len(arr), tc, th, 100 * th / tc if tc else 0))

    sec("6. 持仓替换（rebalance）实际发生次数")
    for pat, label in (("持仓替换", "持仓替换"), ("跌破成本", "成本止损"),
                       ("跌破 MA", "MA止损"), ("峰值回撤", "移动止盈"),
                       ("强制复核", "时间止损"), ("新闻情绪", "事件止损"),
                       ("熔断", "熔断")):
        n = c.execute("SELECT COUNT(*) FROM signal WHERE reasons LIKE ?",
                      ("%" + pat + "%",)).fetchone()[0]
        ncyc = c.execute("SELECT COUNT(DISTINCT cycle_id) FROM signal WHERE reasons LIKE ?",
                         ("%" + pat + "%",)).fetchone()[0]
        print("  %-8s: 行 %6d  覆盖周期 %3d" % (label, n, ncyc))
    print("\nrecommendation 表（真实下发的买卖建议）:")
    for r in c.execute("SELECT action, COUNT(*) n FROM recommendation GROUP BY action"):
        print("   ", dict(r))
    rec = c.execute("SELECT ts, symbol, action, target_qty, ref_price FROM recommendation "
                    "ORDER BY ts").fetchall()
    print("   最早 %s  最晚 %s" % (rec[0]["ts"][:19] if rec else "-",
                                   rec[-1]["ts"][:19] if rec else "-"))
    print("   最近 12 条:")
    for r in rec[-12:]:
        print("     %s %-9s %-5s tq=%s px=%s" % (
            r["ts"][:19], r["symbol"], r["action"], r["target_qty"], r["ref_price"]))
    c.close()


if __name__ == "__main__":
    main()
