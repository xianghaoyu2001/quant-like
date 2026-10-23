# -*- coding: utf-8 -*-
"""资金流深历史回填：新浪 ssl_qsfx_lscjfb 分页接口（可回溯至 2011）。

用法:
    python scripts/backfill_fund_flow_sina.py [--db PATH] [--start YYYY-MM-DD]
                                              [--limit N] [--sleep 0.15] [--pages 12]

映射（与东财口径对齐，阈值差异已在文档注明）:
    main_net        <- r0_net + r1_net   （特大单+大单 = 东财"主力"）
    super_large_net <- r0_net            （特大单）
    large_net       <- r1_net            （大单）
    change_pct      <- changeratio * 100
    turnover_rate / amount 留空（新浪该接口无此字段）

断点续传: 已完成代码追加写入 <db目录>/.fflow_sina_done.txt。
"""
import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

URL = ("https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
       "MoneyFlow.ssl_qsfx_lscjfb")
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
           "Referer": "https://finance.sina.com.cn"}


def daima(sym: str) -> str:
    """sh/sz/bj 前缀（920xxx 属北交所 —— 原实现把它当 sh 导致 331 只静默失败）。"""
    s = str(sym)
    if s.startswith(("4", "8", "920")):
        return "bj" + s
    if s.startswith(("6", "9")):
        return "sh" + s
    return "sz" + s


def fetch_page(session: requests.Session, sym: str, page: int,
               num: int) -> list[dict]:
    r = session.get(URL, params={"page": page, "num": num, "sort": "opendate",
                                 "asc": "0", "daima": daima(sym)},
                    headers=HEADERS, timeout=25)
    return json.loads(r.text)


def fetch_history(session: requests.Session, sym: str, start: str,
                  num: int, max_pages: int) -> list[tuple]:
    """从最新页向历史翻页，直到覆盖 start 或翻完 max_pages。返回升序元组列表。"""
    out, seen = [], set()
    for page in range(1, max_pages + 1):
        try:
            rows = fetch_page(session, sym, page, num)
        except Exception:  # noqa: BLE001
            time.sleep(2.0)
            try:
                rows = fetch_page(session, sym, page, num)
            except Exception:  # noqa: BLE001
                return out
        if not rows:
            break
        reached_start = False
        for r in rows:
            d = r.get("opendate") or ""
            if d < start or d in seen:
                reached_start = True
                continue
            seen.add(d)
            try:
                r0 = float(r.get("r0_net") or 0)
                r1 = float(r.get("r1_net") or 0)
                chg = r.get("changeratio")
                out.append((d, sym, r0 + r1, r0, r1,
                            float(chg) * 100 if chg else None))
            except (TypeError, ValueError):
                continue
        oldest = min(r.get("opendate") or "9999" for r in rows)
        if reached_start or oldest < start:
            break
        time.sleep(0.08)
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=r"D:\ai-quant-data\sandbox\aiq.db")
    ap.add_argument("--start", default="2021-07-01")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sleep", type=float, default=0.15)
    ap.add_argument("--pages", type=int, default=14,
                    help="每股最大翻页数（num=60 时 14 页≈2011 起全史）")
    ap.add_argument("--num", type=int, default=60)
    args = ap.parse_args()

    done_file = Path(args.db).parent / ".fflow_sina_done.txt"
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
    print(f"总股票 {len(syms)}，待回填 {len(todo)}（已完成跳过 {len(done)}）",
          flush=True)

    session = requests.Session()
    buf, total_rows, t0 = [], 0, time.time()
    fails = []
    with done_file.open("a", encoding="utf-8") as dfh:
        for i, sym in enumerate(todo, 1):
            try:
                rows = fetch_history(session, sym, args.start,
                                     args.num, args.pages)
                buf.extend(rows)
                total_rows += len(rows)
                dfh.write(sym + "\n")
                dfh.flush()
            except Exception as e:  # noqa: BLE001
                fails.append((sym, str(e)[:60]))
                print(f"[{i}/{len(todo)}] {sym} 失败: {e}", flush=True)
                time.sleep(2.0)
                continue
            if len(buf) >= 100_000:
                c.executemany("INSERT OR REPLACE INTO fund_flow_daily"
                              "(trade_date, symbol, main_net, super_large_net,"
                              " large_net, change_pct, turnover_rate, amount)"
                              " VALUES(?,?,?,?,?,?,NULL,NULL)", buf)
                c.commit()
                print(f"[{i}/{len(todo)}] 累计 {total_rows} 行（已落库）",
                      flush=True)
                buf.clear()
            if i % 250 == 0:
                el = time.time() - t0
                eta = el / i * (len(todo) - i)
                print(f"[{i}/{len(todo)}] 累计行 {total_rows}，耗时 {el:.0f}s，"
                      f"预计剩余 {eta:.0f}s，失败 {len(fails)}", flush=True)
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
    n, lo, hi = c.execute("SELECT COUNT(*), MIN(trade_date), MAX(trade_date)"
                          " FROM fund_flow_daily").fetchone()
    cov = c.execute("""SELECT COUNT(DISTINCT trade_date),
                              COUNT(DISTINCT symbol) FROM fund_flow_daily"""
                    ).fetchone()
    print(f"\n完成：{n} 行，范围 {lo} ~ {hi}，覆盖 {cov[1]} 只股票 / "
          f"{cov[0]} 个交易日；失败 {len(fails)} 只")
    c.close()


if __name__ == "__main__":
    main()
