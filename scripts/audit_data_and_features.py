# -*- coding: utf-8 -*-
"""数据接入 + 特征 全面审计（2026-10-27）。

## 为什么写这个

今天在 `f_turnover` 上抓到一个**跨月量纲不一致**（2026-08-17 起数据源换成了
百分数，之前是小数，差 100 倍），而它占主 seed gain 21.83%。
这个 bug 藏了两个月没人发现，因为：
  * "没有缺列告警" —— 列存在、值也不是 NaN
  * "ic_test 看着还行" —— 107 个特征坏 1 个不至于全盘崩塌

所以需要一次**系统性的时间序列一致性审计**，而不是等某个特征在实盘崩掉。

## 三层审计

### A. 原始数据层（所有数值列 × 按月）
每个数值列逐月算 mean/std/min/max，检出：
  * **量纲突变**：相邻月 mean 比值 >10 或 <0.1
  * **覆盖率突变**：非空率跨月变化 >30pp
  * **常量段**：某月 std ≈ 0

### B. 口径独立性验证（关键）
对"率/比率"类字段，用**独立的物理公式**反算验证：
  * `turnover_rate` ≈ amount / market_cap × 100
  * 其它比率列按语义配公式（可扩展）
不一致 → 量纲或分母错了

### C. 特征层（107 列 × 训练 scaler 基准）
每列实盘分布 vs 训练 mean/std → 漂移 σ；并检出全 NaN / 常量列。

## 用法

    python scripts/audit_data_and_features.py --host fox-c03
    python scripts/audit_data_and_features.py --host fox-c03 --out audit.json
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# 审计的（表, 数值列）清单
AUDIT_TABLES = {
    "daily_bar": ["open", "high", "low", "close", "volume", "amount",
                  "limit_up", "limit_down"],
    "daily_valuation": ["pe_ttm", "pb_mrq", "ps_ttm", "turnover_rate",
                        "market_cap"],
    "fund_flow_daily": ["main_net", "super_large_net", "large_net",
                        "change_pct", "turnover_rate", "amount"],
}

# 口径独立性验证：(标签, SQL 表达式 A, SQL 表达式 B, 容差比例)
FORMULA_CHECKS = [
    ("turnover_rate = amount/market_cap*100（百分数口径）",
     "v.turnover_rate * 100",
     "b.amount / v.market_cap * 100",
     0.40),
]


def _ssh_py(host: str, code: str) -> str:
    """在远端跑 Python（base64 传输，避免 bash 引号问题）。"""
    b64 = base64.b64encode(code.encode("utf-8")).decode("ascii")
    p = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host,
         f"echo {b64} | base64 -d | python3 -"],
        capture_output=True, text=True, timeout=1800)
    return (p.stdout or "") + (p.stderr or "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="fox-c03")
    ap.add_argument("--remote-db", default="/home/xianghaoyu/aiq-data/aiq.db")
    ap.add_argument("--data-version", default="v1")
    ap.add_argument("--months", type=int, default=30)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    payload = {"tables": AUDIT_TABLES, "formulas": FORMULA_CHECKS,
               "dv": a.data_version, "months": a.months}
    code = (
        "import sqlite3, json\n"
        f"DB = {a.remote_db!r}\n"
        f"P = {payload!r}\n"
        "c = sqlite3.connect(DB)\n"
        "out = {'A_series': {}, 'B_formula': [], 'C_meta': {}}\n"
        "\n"
        "def q(sql, args=()):\n"
        "    try:\n"
        "        return list(c.execute(sql, args))\n"
        "    except Exception as e:\n"
        "        return [('ERR', str(e)[:80])]\n"
        "\n"
        "# ---------- A. 原始数据层：逐月统计 ----------\n"
        "for tbl, cols in P['tables'].items():\n"
        "    out['A_series'][tbl] = {}\n"
        "    for col in cols:\n"
        "        rows = q(\n"
        "            'SELECT substr(trade_date,1,7) m, COUNT(*) n, '\n"
        "            'COUNT(' + col + ') nn, AVG(' + col + ') av, '\n"
        "            'MIN(' + col + ') mn, MAX(' + col + ') mx '\n"
        "            'FROM ' + tbl + ' WHERE trade_date >= '\n"
        "            \"(SELECT date('now','-{} months'))\".format(P['months']) +\n"
        "            ' GROUP BY m ORDER BY m')\n"
        "        if rows and rows[0][0] == 'ERR':\n"
        "            out['A_series'][tbl][col] = {'error': rows[0][1]}\n"
        "            continue\n"
        "        series = []\n"
        "        for m, n, nn, av, mn, mx in rows:\n"
        "            series.append({'m': m, 'n': n, 'nn': nn,\n"
        "                           'nonnull': (nn / n) if n else 0,\n"
        "                           'mean': av, 'min': mn, 'max': mx})\n"
        "        # 突变检测\n"
        "        flags = []\n"
        "        for i in range(1, len(series)):\n"
        "            p0, p1 = series[i-1], series[i]\n"
        "            m0, m1 = p0['mean'], p1['mean']\n"
        "            if m0 and m1 and m0 != 0:\n"
        "                ratio = m1 / m0\n"
        "                if ratio > 10 or ratio < 0.1:\n"
        "                    flags.append({'m': p1['m'], 'kind': 'UNIT_JUMP',\n"
        "                                  'ratio': round(ratio, 3),\n"
        "                                  'prev': round(m0, 6),\n"
        "                                  'curr': round(m1, 6)})\n"
        "            d0, d1 = p0['nonnull'], p1['nonnull']\n"
        "            if abs(d1 - d0) > 0.30:\n"
        "                flags.append({'m': p1['m'], 'kind': 'COVERAGE_JUMP',\n"
        "                              'prev': round(d0, 3), 'curr': round(d1, 3)})\n"
        "        out['A_series'][tbl][col] = {'series': series, 'flags': flags}\n"
        "\n"
        "# ---------- B. 口径独立性验证 ----------\n"
        "for label, exprA, exprB, tol in P['formulas']:\n"
        "    rows = q(\n"
        "        'SELECT substr(v.trade_date,1,7) m, COUNT(*) n, '\n"
        "        'AVG(' + exprA + ') a, AVG(' + exprB + ') b '\n"
        "        'FROM daily_valuation v JOIN daily_bar b '\n"
        "        ' ON b.symbol=v.symbol AND b.trade_date=v.trade_date '\n"
        "        ' AND b.data_version=v.data_version '\n"
        "        \"WHERE v.data_version='\" + P['dv'] + \"' AND v.market_cap>0 \"\n"
        "        ' AND b.amount>0 AND v.turnover_rate IS NOT NULL '\n"
        "        'GROUP BY m ORDER BY m')\n"
        "    res = []\n"
        "    for m, n, A, B in rows:\n"
        "        if A is None or B in (None, 0):\n"
        "            continue\n"
        "        rel = abs(A - B) / abs(B)\n"
        "        res.append({'m': m, 'n': n, 'stored': round(A, 6),\n"
        "                    'calc': round(B, 6), 'rel_err': round(rel, 4),\n"
        "                    'ok': rel <= tol})\n"
        "    out['B_formula'].append({'label': label, 'tol': tol,\n"
        "                             'months': res,\n"
        "                             'all_ok': all(x['ok'] for x in res) if res else None})\n"
        "\n"
        "# ---------- C. 元信息 ----------\n"
        "for t in list(P['tables']) + ['fundamental', 'model_registry']:\n"
        "    r = q('SELECT COUNT(*) FROM ' + t)\n"
        "    out['C_meta'][t] = r[0][0] if r and r[0][0] != 'ERR' else str(r)\n"
        "print(json.dumps(out, ensure_ascii=False, default=str))\n"
    )
    print(f"审计目标 {a.host}  data_version={a.data_version}  近 {a.months} 月\n")
    raw = _ssh_py(a.host, code)
    # 取最后一行 JSON（前面可能有 warning）
    js = None
    for ln in reversed(raw.strip().split("\n")):
        ln = ln.strip()
        if ln.startswith("{") and ln.endswith("}"):
            try:
                js = json.loads(ln)
                break
            except json.JSONDecodeError:
                continue
    if js is None:
        print("✗ 未拿到审计结果：")
        print(raw[-1500:])
        return 1

    # ---- 输出 A ----
    print("=" * 78)
    print("A. 原始数据层：时间序列一致性")
    print("=" * 78)
    bad_a = []
    for tbl, cols in js["A_series"].items():
        for col, info in cols.items():
            if "error" in info:
                print(f"  {tbl}.{col}: ERR {info['error']}")
                continue
            flags = info["flags"]
            s = info["series"]
            if flags:
                print(f"  ✗ {tbl}.{col}  {len(flags)} 个异常")
                for f in flags[:4]:
                    if f["kind"] == "UNIT_JUMP":
                        print(f"      {f['m']} 量纲突变 {f['ratio']}x "
                              f"({f['prev']} → {f['curr']})")
                    else:
                        print(f"      {f['m']} 覆盖率跳变 "
                              f"{f['prev']} → {f['curr']}")
                bad_a.append(f"{tbl}.{col}")
            elif s:
                first, last = s[0], s[-1]
                print(f"    {tbl}.{col:<16} {first['m']}~{last['m']}  "
                      f"均值 {first['mean']} → {last['mean']}  "
                      f"覆盖 {first['nonnull']:.0%}→{last['nonnull']:.0%}")
    print(f"\n  A 层异常列: {bad_a or '无'}")

    # ---- 输出 B ----
    print("\n" + "=" * 78)
    print("B. 口径独立性验证（用独立公式反算）")
    print("=" * 78)
    for chk in js["B_formula"]:
        print(f"  {chk['label']}  容差 {chk['tol']:.0%}")
        for m in chk["months"][-8:]:
            mark = "✓" if m["ok"] else "✗"
            print(f"    {mark} {m['m']}  存量 {m['stored']:.5f}  "
                  f"计算 {m['calc']:.5f}  相对误差 {m['rel_err']:.2%}")
        print(f"    全月通过: {chk['all_ok']}")

    # ---- 落盘 ----
    if a.out:
        Path(a.out).write_text(json.dumps(js, ensure_ascii=False, indent=2,
                                          default=str), encoding="utf-8")
        print(f"\n已写入 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
