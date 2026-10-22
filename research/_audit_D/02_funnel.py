# -*- coding: utf-8 -*-
"""D 审计：决策漏斗实测归因（生产库只读，解析 signal.reasons）。

方法论：signal 表每周期写入全部 recs 行（~2293），reasons 按决策链**代码顺序**
追加。因此对每个"combine 候选"（reasons 含 'ML 排名前 K'）可复原它被哪一层
（第一个 kill 标签）拦下。层序即 decision.py + aggregate.py 的代码顺序。
"""
import sqlite3
import re
from collections import Counter, defaultdict, OrderedDict

DB = "file:E:/aiq-portable/data/aiq.db?mode=ro"

# (layer key, 标签匹配串, 来源文件)  —— 顺序 = 代码执行顺序
LAYERS = [
    ("L1_combine_topk",      "ML 排名前 K",        "aggregator.combine"),
    ("L2_held",              "已持仓，不加仓",       "decision.py:222"),
    ("L3_cooldown",          "24h 内卖出过",        "decision.py:242"),
    ("L4_weak_drawdown",     "弱市极端超跌过滤",     "decision.py:258"),
    ("L5_trend",             "趋势过滤",            "decision.py:97"),
    ("L6_bad_news",          "利空过滤",            "decision.py:308"),
    ("L7_llm_veto",          "LLM 高确信卖出",      "decision.py:329"),
    ("L8_empty_gate",        "择时空仓门",          "decision.py:353"),
    ("L9_star_cap",          "科创板候选超上限",     "decision.py:368"),
    ("L10_low_breadth",      "低宽度建仓平滑",       "decision.py:379"),
    ("L11_cap_maxpos",       "持仓数已达上限",       "risk_rules.py:271"),
    ("L12_ind_frac",         "超上限 25%",          "risk_rules.py:293"),
    ("L13_ind_topk",         "TOP-K 配额",          "risk_rules.py:345"),
]

KILL_ORDER = [k for k, _, _ in LAYERS[1:]]  # L1 不是 kill


def conn():
    c = sqlite3.connect(DB, uri=True, timeout=60)
    c.row_factory = sqlite3.Row
    return c


def classify(reasons: str):
    """返回 (first_kill_layer or None, all_layers_present list)"""
    t = reasons or ""
    present = []
    first = None
    for key, pat, _src in LAYERS:
        if pat in t:
            present.append(key)
            if key != "L1_combine_topk" and first is None:
                first = key
    return first, present


def main():
    c = conn()
    cyc = c.execute("SELECT cycle_id, ts, n_recs, status FROM cycle_log ORDER BY ts").fetchall()
    cyc_ts = {r["cycle_id"]: r["ts"] for r in cyc}
    print("== cycle_log: %d 条, n_recs=0 的 %d 条 ==" % (
        len(cyc), sum(1 for r in cyc if (r["n_recs"] or 0) == 0)))

    # 1) 总览：action 分布
    tot = c.execute("SELECT action, COUNT(*) n FROM signal GROUP BY action").fetchall()
    print("signal action 分布:", {r["action"]: r["n"] for r in tot})

    # 2) 候选（top-K）全景
    q = ("SELECT cycle_id, symbol, action, raw_score, final_score, ml_score, "
         "is_candidate, reasons FROM signal WHERE reasons LIKE '%ML 排名前 K%'")
    rows = c.execute(q).fetchall()
    print("\n== 含 'ML 排名前 K' 的行: %d，覆盖 %d 个周期 ==" % (
        len(rows), len({r["cycle_id"] for r in rows})))

    per_cycle = defaultdict(list)
    for r in rows:
        per_cycle[r["cycle_id"]].append(r)

    first_kill = Counter()
    cand_by_action = Counter()
    trunc = 0
    detail = defaultdict(int)
    for cid, rs in per_cycle.items():
        for r in rs:
            fk, present = classify(r["reasons"])
            cand_by_action[r["action"]] += 1
            if len((r["reasons"] or "")) >= 495:
                trunc += 1
            if r["action"] == "buy":
                first_kill["__SURVIVED_BUY__"] += 1
            elif fk is not None:
                first_kill[fk] += 1
                detail[(fk, r["action"])] += 1
            else:
                first_kill["__UNKNOWN_HOLD__"] += 1
    n_cand = len(rows)
    print("候选最终 action:", dict(cand_by_action), " 被 500 字符截断的行:", trunc)
    print("\n-- 逐层归因（每个候选只计入其**第一个** kill 层）--")
    print("%-22s %8s %8s %8s" % ("layer", "killed", "%候选", "剩余累计"))
    alive = n_cand
    print("%-22s %8s %7s%% %8d" % ("L1 combine top-K 起点", "-", "-", alive))
    for key, pat, src in LAYERS[1:]:
        k = first_kill.get(key, 0)
        alive -= k
        pct = 100.0 * k / n_cand if n_cand else 0
        print("%-22s %8d %7.1f%% %8d   [%s]" % (key, k, pct, alive, src))
    print("%-22s %8d %7.1f%% %8d" % ("SURVIVED -> buy", first_kill.get("__SURVIVED_BUY__", 0),
                                     100.0 * first_kill.get("__SURVIVED_BUY__", 0) / n_cand, alive))
    print("%-22s %8d %7.1f%%" % ("UNKNOWN (hold 无 kill 标签)", first_kill.get("__UNKNOWN_HOLD__", 0),
                                 100.0 * first_kill.get("__UNKNOWN_HOLD__", 0) / n_cand))

    # 3) 每周期候选数分布
    cnt = Counter(len(v) for v in per_cycle.values())
    print("\n-- 每周期候选数分布:", dict(sorted(cnt.items())))

    # 4) 分年度/分月
    mon = defaultdict(lambda: [0, 0, 0])  # cand, buy, hold_killed
    for cid, rs in per_cycle.items():
        ts = (cyc_ts.get(cid) or "")[:7]
        for r in rs:
            mon[ts][0] += 1
            if r["action"] == "buy":
                mon[ts][1] += 1
            else:
                mon[ts][2] += 1
    print("\n-- 按月：候选 / 成交 buy / 转 hold --")
    for m in sorted(mon):
        a, b, h = mon[m]
        print("  %s  cand=%4d buy=%3d hold=%4d" % (m, a, b, h))

    # 5) board 分布（final_score 量化证据）
    print("\n== board_pool_normalize 取证：最近 40 个候选的 final_score/raw_score ==")
    last = rows[-40:]
    print("%-12s %-9s %-1s %8s %8s %8s %s" % ("cycle", "symbol", "a", "final", "raw", "ml", "reasons"))
    for r in last:
        print("%-12s %-9s %-1s %8.4f %8.4f %8.4f %s" % (
            r["cycle_id"][-12:], r["symbol"], (r["action"] or "?")[:1],
            r["final_score"] or 0, r["raw_score"] or 0, r["ml_score"] or 0,
            (r["reasons"] or "")[:150].replace("\n", " ")))

    # 6) 每周期 buy 数量与 n_recs 对照
    print("\n== 有 buy 的周期统计 ==")
    buyc = c.execute("SELECT cycle_id, COUNT(*) n, GROUP_CONCAT(symbol) s FROM signal "
                     "WHERE action='buy' GROUP BY cycle_id").fetchall()
    print("有 buy 的周期数: %d" % len(buyc))
    sellc = c.execute("SELECT cycle_id, COUNT(*) n FROM signal "
                      "WHERE action='sell' GROUP BY cycle_id").fetchall()
    print("有 sell 的周期数: %d" % len(sellc))
    c.close()


if __name__ == "__main__":
    main()
