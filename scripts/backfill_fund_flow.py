# -*- coding: utf-8 -*-
"""资金流历史回填：东财 push2his fflow daykline（上限约 120 个交易日）。

用法:
    python scripts/backfill_fund_flow.py [--db PATH] [--start YYYY-MM-DD]
                                          [--limit N] [--sleep 0.25]

说明:
- 端点每次返回单只股票最近 ~120 个交易日（lmt 无效），故只能补最近半年；
  更深历史东财不再公开。与每日即时快照任务衔接后覆盖率持续累积。
- 字段映射已实测破解（零和校验通过）：f52=主力 f53=小单 f54=中单
  f55=大单 f56=超大单；f62=收盘 f63=涨跌%。turnover_rate/amount 本端点
  不提供，保持 NULL。
- 断点续传：已完成代码追加写入 <db目录>/.fflow_backfill_done.txt，重跑自动跳过。
"""
import argparse
import sqlite3
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

URL = "https://push2his.eastmoney.com/api/qt/stock/fflow/daykline/get"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
           "Referer": "https://quote.eastmoney.com/"}
BASE_PARAMS = {"lmt": 0, "klt": 101,
               "fields1": "f1,f2,f3,f7",
               "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61,f62,f63",
               "ut": "b2884a393a59ad64002292a3e90d46a5"}


def secid(sym: str) -> str:
    return ("1." if sym.startswith(("6", "9")) else "0.") + sym


def fetch_one(session: requests.Session, sym: str) -> list[tuple]:
    r = session.get(URL, params={**BASE_PARAMS, "secid": secid(sym)},
                    headers=HEADERS, timeout=15)
    kl = ((r.json() or {}).get("data") or {}).get("klines") or []
    out = []
    for line in kl:
        f = line.split(",")
        if len(f) < 13:
            continue
        try:
            # 实测映射（零和校验锁定）：idx1=主力净 idx4=大单净 idx5=超大单净
            # idx11=收盘价 idx12=涨跌%（此前 idx4/idx3 写反且把收盘当涨幅）
            out.append((f[0], sym, float(f[1]), float(f[5]), float(f[4]),
                        float(f[12]) if f[12] else None))
        except ValueError:
            continue
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=r"D:\ai-quant-data\sandbox\aiq.db")
    ap.add_argument("--start", default="2020-01-01",
                    help="只保留该日期及以后（端点本身仅回 ~120 日）")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 只（调试用）")
    ap.add_argument("--sleep", type=float, default=0.25)
    args = ap.parse_args()

    done_file = Path(args.db).parent / ".fflow_backfill_done.txt"
    done = set()
    if done_file.exists():
        done = set(done_file.read_text(encoding="utf-8").split())

    c = sqlite3.connect(args.db)
    syms = [r[0] for r in c.execute(
        "SELECT DISTINCT symbol FROM daily_bar WHERE symbol != '000300' "
        "ORDER BY symbol")]
    todo = [s for s in syms if s not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"总股票 {len(syms)}，待回填 {len(todo)}（已完成跳过 {len(done & set(syms))}）")

    session = requests.Session()
    buf, total_rows, t0 = [], 0, time.time()
    with done_file.open("a", encoding="utf-8") as dfh:
        for i, sym in enumerate(todo, 1):
            try:
                rows = [(d, s, mn, sl, lg, chg)
                        for (d, s, mn, sl, lg, chg) in fetch_one(session, sym)
                        if d >= args.start]
                buf.extend(rows)
                total_rows += len(rows)
                dfh.write(sym + "\n")
                dfh.flush()
            except Exception as e:  # noqa: BLE001
                print(f"[{i}/{len(todo)}] {sym} 失败: {e}", flush=True)
                time.sleep(1.0)
                continue
            if len(buf) >= 50000:
                c.executemany("INSERT OR REPLACE INTO fund_flow_daily"
                              "(trade_date, symbol, main_net, super_large_net,"
                              " large_net, change_pct, turnover_rate, amount)"
                              " VALUES(?,?,?,?,?,?,NULL,NULL)", buf)
                c.commit()
                buf.clear()
            if i % 200 == 0:
                el = time.time() - t0
                print(f"[{i}/{len(todo)}] 累计行 {total_rows}，耗时 {el:.0f}s，"
                      f"预计剩余 {(el / i * (len(todo) - i)):.0f}s", flush=True)
            time.sleep(args.sleep)
    if buf:
        c.executemany("INSERT INTO fund_flow_daily"
                      "(trade_date, symbol, main_net, super_large_net,"
                      " large_net, change_pct, turnover_rate, amount, source)"
                      " VALUES(?,?,?,?,?,?,NULL,NULL,'sina')"
                      " ON CONFLICT(trade_date, symbol) DO UPDATE SET"
                      " main_net=excluded.main_net,"
                      " super_large_net=excluded.super_large_net,"
                      " large_net=excluded.large_net,"
                      " change_pct=COALESCE(excluded.change_pct, fund_flow_daily.change_pct),"
                      " source='sina'", buf)
        c.commit()
    n = c.execute("SELECT COUNT(*), MIN(trade_date), MAX(trade_date) "
                  "FROM fund_flow_daily").fetchone()
    print(f"完成：表内共 {n[0]} 行，范围 {n[1]} ~ {n[2]}")
    c.close()


if __name__ == "__main__":
    main()
