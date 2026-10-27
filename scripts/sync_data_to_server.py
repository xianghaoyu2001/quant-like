# -*- coding: utf-8 -*-
"""本地 → 服务器 数据同步（2026-10-27）—— 带类型校验，防止把 NULL 变空串。

## 为什么写它

2026-10-27 我用临时脚本把本地数据通过 CSV 导到服务器，结果：
  Python `None` → CSV 写出成空字符串 `''` → SQLite 存成 **text 类型**
  → 667 行 amount、2,250 行估值变成 `''` 而非 `NULL`
  → 训练时 `could not convert string to float: ''`，23 只股票特征计算失败

**根因**：CSV 没有类型，空串与 NULL 无法区分。临时脚本又没做校验。

本脚本三条防线：
  1. 导出时显式把空值写成 CSV 的空字段，导入时**统一转成 None**（→ SQLite NULL）
  2. 导入后**校验**：任何数值列出现 text 类型即报错并列出
  3. `--check-only` 可单独跑校验，不导入

## 用法

    # 从本地导出并推送到服务器
    python scripts/sync_data_to_server.py --host fox-c03 --range 2026-06-25:2026-10-26

    # 只校验服务器数据有无类型污染
    python scripts/sync_data_to_server.py --host fox-c03 --check-only
"""
from __future__ import annotations

import argparse
import csv
import gzip
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# 数值列：任何一格为空串/NULL 混入 text 都算污染
NUMERIC_COLS = {
    "daily_bar": ("open", "high", "low", "close", "volume", "amount",
                  "limit_up", "limit_down"),
    "daily_valuation": ("pe_ttm", "pb_mrq", "ps_ttm", "turnover_rate",
                        "market_cap"),
}


def _to_num(v):
    """CSV 字符串 → float 或 None。空串/None/nan 一律 None（→ SQLite NULL）。"""
    if v is None:
        return None
    s = str(v).strip()
    if s == "" or s.lower() in ("none", "nan", "null"):
        return None
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _check_server(host: str, remote_db: str) -> int:
    """校验服务器数值列有无 text/空串污染。

    2026-10-27：直接用 `ssh python3 -c "<代码>"` 会被 bash 引号吃掉（实测报
    syntax error near unexpected token）。改为 **base64 传输**，彻底避开转义。
    """
    import base64

    code = (
        "import sqlite3\n"
        f"c = sqlite3.connect({remote_db!r})\n"
        f"NUM = {NUMERIC_COLS!r}\n"
        "bad = []\n"
        "for tbl, cols in NUM.items():\n"
        "    for col in cols:\n"
        "        n = c.execute(\n"
        "            'SELECT COUNT(*) FROM ' + tbl + ' WHERE ' + col + \"='' \"\n"
        "            + ' OR typeof(' + col + \")='text'\"\n"
        "        ).fetchone()[0]\n"
        "        if n:\n"
        "            bad.append((tbl, col, n))\n"
        "print('CONTAMINATED' if bad else 'CLEAN')\n"
        "for t, c2, n in bad:\n"
        "    print('  %s.%s: %d 行 text/空串' % (t, c2, n))\n"
        "c.close()\n"
    )
    b64 = base64.b64encode(code.encode("utf-8")).decode("ascii")
    p = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host,
         f"echo {b64} | base64 -d | python3 -"],
        capture_output=True, text=True)
    out = (p.stdout or "") + (p.stderr or "")
    print(out.strip())
    return 1 if "CONTAMINATED" in out else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="fox-c03")
    ap.add_argument("--remote-db", default="/home/xianghaoyu/aiq-data/aiq.db")
    ap.add_argument("--remote-dir", default="/home/xianghaoyu/aiq-data/sync")
    ap.add_argument("--range", default="", help="lo:hi；缺省用最近 5 个交易日")
    ap.add_argument("--data-version", default="v1")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if a.check_only:
        return _check_server(a.host, a.remote_db)

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore
    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = a.data_version

    if a.range:
        lo, hi = [x.strip() for x in a.range.split(":")]
    else:
        ds = [str(r["trade_date"]) for r in store.query(
            "SELECT DISTINCT trade_date FROM daily_bar WHERE data_version=? "
            "ORDER BY trade_date DESC LIMIT 5", (dv,))]
        lo, hi = min(ds), max(ds)
    print(f"同步区间 {lo} ~ {hi}  data_version={dv}")

    tmp = Path(tempfile.mkdtemp(prefix="aiq_sync_"))
    sent = {}
    # --- 日线（区间内整行）---
    cols = [r["name"] for r in store.query("PRAGMA table_info(daily_bar)")]
    rows = list(store.query(
        f"SELECT {','.join(cols)} FROM daily_bar WHERE data_version=? "
        "AND trade_date BETWEEN ? AND ?", (dv, lo, hi)))
    f1 = tmp / "bars.csv"
    with open(f1, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in rows:
            w.writerow(["" if r[c] is None else r[c] for c in cols])
    sent["daily_bar"] = len(rows)
    print(f"  daily_bar: {len(rows):,} 行")

    # --- 估值（区间内整行）---
    vcols = [r["name"] for r in store.query("PRAGMA table_info(daily_valuation)")]
    rows2 = list(store.query(
        f"SELECT {','.join(vcols)} FROM daily_valuation WHERE data_version=? "
        "AND trade_date BETWEEN ? AND ?", (dv, lo, hi)))
    f2 = tmp / "valuation.csv"
    with open(f2, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(vcols)
        for r in rows2:
            w.writerow(["" if r[c] is None else r[c] for c in vcols])
    sent["daily_valuation"] = len(rows2)
    print(f"  daily_valuation: {len(rows2):,} 行")

    if a.dry_run:
        print(f"[dry-run] 未传输（临时目录 {tmp}）")
        return 0

    # --- 上传 ---
    subprocess.run(["ssh", "-o", "BatchMode=yes", a.host,
                    f"mkdir -p {a.remote_dir}"], check=True)
    subprocess.run(["scp", "-o", "BatchMode=yes", str(f1), str(f2),
                    f"{a.host}:{a.remote_dir}/"], check=True)
    print("  已上传")

    # --- 服务器端导入（关键：空串 → None）---
    imp = f'''
import csv, sqlite3
from pathlib import Path
DB = {a.remote_db!r}; D = Path({a.remote_dir!r})
c = sqlite3.connect(DB); c.execute("PRAGMA journal_mode=WAL")
NUM = {NUMERIC_COLS!r}

def num(v):
    s = ("" if v is None else str(v)).strip()
    if s == "" or s.lower() in ("none", "nan", "null"):
        return None
    try:
        return float(s)
    except ValueError:
        return None

def rows(p):
    with open(p, encoding="utf-8") as f:
        r = csv.reader(f); hdr = next(r)
        for x in r: yield dict(zip(hdr, x))

n = 0
for d in rows(D / "bars.csv"):
    vals = []
    for k, v in d.items():
        vals.append(num(v) if k in NUM["daily_bar"] else (v or None))
    c.execute("INSERT OR REPLACE INTO daily_bar(" + ",".join(d.keys()) + ") "
              "VALUES(" + ",".join("?" * len(d)) + ")", vals)
    n += 1
c.commit(); print(f"  daily_bar 导入 {{n:,}} 行")

n = 0
for d in rows(D / "valuation.csv"):
    vals = []
    for k, v in d.items():
        vals.append(num(v) if k in NUM["daily_valuation"] else (v or None))
    c.execute("INSERT OR REPLACE INTO daily_valuation(" + ",".join(d.keys()) + ") "
              "VALUES(" + ",".join("?" * len(d)) + ")", vals)
    n += 1
c.commit(); print(f"  daily_valuation 导入 {{n:,}} 行")

# 校验
bad = []
for tbl, cols in NUM.items():
    for col in cols:
        k = c.execute(f"SELECT COUNT(*) FROM {{tbl}} WHERE {{col}}='' "
                      f"OR typeof({{col}})='text'").fetchone()[0]
        if k: bad.append((tbl, col, k))
print("CLEAN" if not bad else f"CONTAMINATED {{bad}}")
c.close()
'''
    (tmp / "import.py").write_text(imp, encoding="utf-8")
    subprocess.run(["scp", "-o", "BatchMode=yes", str(tmp / "import.py"),
                    f"{a.host}:{a.remote_dir}/"], check=True)
    p = subprocess.run(["ssh", "-o", "BatchMode=yes", a.host,
                        f"cd {a.remote_dir} && python3 import.py"],
                       capture_output=True, text=True)
    out = (p.stdout or "") + (p.stderr or "")
    print(out.strip())
    if "CONTAMINATED" in out:
        print("✗ 导入后仍有类型污染 —— 需排查")
        return 1
    print("✓ 同步完成且类型干净")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
