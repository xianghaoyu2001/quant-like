#!/usr/bin/env python
"""资金流回补/抓取（新浪源，严格节流 + 口径对齐）。

背景与设计（2026-09-11 限流事故后重写）：
- 事故①：补漏脚本与 daily_update 的 fetch 并发打新浪 → 双源被限（456），
  585 只被误伤。→ 本脚本用**单实例文件锁**，绝不与其它抓取并发。
- 事故②：回补用 r0_net+r1_net（主力净额），而生产每日用同花顺 `净额`
  （总净额）——同字段两种口径，跨源混用会造成特征分布漂移（同 roe 遮蔽
  一类病）。→ 本脚本 main_net 用新浪 **netamount（总净额）**，与 THS 对齐。

节流策略（核心）：
1. 串行单流，绝无并发；单实例锁防重叠。
2. 每股请求间隔 delay + 随机抖动（默认 0.6s ± 0.3s）。
3. 失败指数退避 5→10→20→40→80→120s，绝不立即重试。
4. 连续失败达 breaker（默认 8）即熔断退出——把 IP 从限流里救出来，
   已抓部分照常落库（upsert 幂等，可断点续跑）。
5. 每轮结束打印进度，便于外部温和轮询（无需高频探测）。

用法：
  python scripts/fund_flow_backfill.py --db <aiq.db> --mode gap       # 只补缺失股
  python scripts/fund_flow_backfill.py --db <aiq.db> --mode all --start 2026-08-27
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
import sys
import time
from pathlib import Path

import requests

URL = ("https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
       "MoneyFlow.ssl_qsfx_lscjfb")
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
           "Referer": "https://finance.sina.com.cn"}


class CircuitOpen(RuntimeError):
    """连续失败达阈值——熔断（避免把 IP 越拉越死）。"""


class Pacer:
    """请求节流器：固定间隔+抖动 + 失败指数退避 + 熔断。"""

    def __init__(self, base: float, jitter: float, backoff0: float,
                 max_backoff: float, breaker: int) -> None:
        self.base, self.jitter = base, jitter
        self.backoff0, self.max_backoff, self.breaker = backoff0, max_backoff, breaker
        self.consec_fail = 0

    def wait(self) -> None:
        time.sleep(self.base + random.random() * self.jitter)

    def ok(self) -> None:
        self.consec_fail = 0

    def fail(self, err: str) -> None:
        self.consec_fail += 1
        if self.consec_fail >= self.breaker:
            raise CircuitOpen(
                f"连续失败 {self.consec_fail} 次达熔断阈值，中止（末次: {err[:80]}）")
        back = min(self.backoff0 * (2 ** (self.consec_fail - 1)), self.max_backoff)
        print(f"  [退避] 连续失败 {self.consec_fail}，休眠 {back:.0f}s（{err[:60]}）",
              flush=True)
        time.sleep(back)


def _daima(sym: str) -> str:
    return ("sh" if sym.startswith(("6", "9")) else "sz") + sym


def fetch_history(session: requests.Session, sym: str, start: str,
                  num: int = 60, pages: int = 2, timeout: int = 25) -> list[tuple]:
    """翻页取该股资金流（最新页向历史），返回升序元组。

    口径（2026-09-11 实测锁定）：main_net = **r0_net + r1_net**（主力净额 =
    特大单+大单）——实证生产库 THS 日更日与历史 2025 数据**均精确等于**该式
    （5/5 只逐只吻合，相关 1.0000）；新浪 `netamount`（总净额）与之相关仅 0.99
    且比值 0.87~0.98，**不可替代**（误用会造成跨源分布漂移，同 roe 病）。
    super_large_net=r0_net、large_net=r1_net（与 THS 口径一致）。
    """
    out, seen = [], set()
    for page in range(1, pages + 1):
        r = session.get(URL, params={"page": page, "num": num, "sort": "opendate",
                                     "asc": "0", "daima": _daima(sym)},
                        headers=HEADERS, timeout=timeout)
        if r.status_code != 200 or not r.text.startswith("["):
            raise RuntimeError(f"HTTP {r.status_code} / 非JSON响应")
        rows = json.loads(r.text)
        if not rows:
            break
        reached = False
        for x in rows:
            d = x.get("opendate") or ""
            if d < start or d in seen:
                reached = True
                continue
            seen.add(d)
            try:
                r0 = float(x.get("r0_net") or 0)
                r1 = float(x.get("r1_net") or 0)
                chg = x.get("changeratio")
                out.append((d, sym, r0 + r1, r0, r1,
                            float(chg) * 100 if chg not in (None, "") else None))
            except (TypeError, ValueError):
                continue
        oldest = min((x.get("opendate") or "9999") for x in rows)
        if reached or oldest < start:
            break
    return sorted(out)


def _acquire_lock(db: str) -> str:
    """单实例锁：防止与自身/其它抓取任务并发（并发是 2026-09-11 限流事故主因）。"""
    lock = str(Path(db).parent / ".fund_flow_fetch.lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return lock
    except FileExistsError:
        try:
            old = int(Path(lock).read_text().strip())
            os.kill(old, 0)  # 存活则真并发
        except (ValueError, ProcessLookupError, OSError):
            os.remove(lock)  # 陈旧锁
            return _acquire_lock(db)
        raise SystemExit(f"已有资金流抓取在运行（pid {old}），拒绝并发（防限流）")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--mode", choices=("gap", "all"), default="gap")
    ap.add_argument("--start", default="2026-08-25")
    ap.add_argument("--ref", default=None, help="gap 模式参照日（缺省=资金流最新日）")
    ap.add_argument("--delay", type=float, default=0.6)
    ap.add_argument("--jitter", type=float, default=0.3)
    ap.add_argument("--breaker", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    lock = _acquire_lock(args.db)
    c = sqlite3.connect(args.db, timeout=60)
    try:
        if args.mode == "gap":
            ref = args.ref or c.execute(
                "SELECT MAX(trade_date) FROM fund_flow_daily").fetchone()[0]
            syms = [r[0] for r in c.execute(
                "SELECT symbol FROM daily_bar WHERE trade_date=? AND symbol NOT IN "
                "(SELECT symbol FROM fund_flow_daily WHERE trade_date=?) "
                "AND symbol NOT LIKE '920%' AND symbol NOT LIKE '8%' "
                "AND symbol != '000300' ORDER BY symbol", (ref, ref))]
            print(f"[gap] 参照日 {ref}，待补 {len(syms)} 只", flush=True)
        else:
            syms = [r[0] for r in c.execute(
                "SELECT DISTINCT symbol FROM daily_bar WHERE symbol NOT LIKE '920%' "
                "AND symbol NOT LIKE '8%' AND symbol != '000300' ORDER BY symbol")]
            print(f"[all] 全量 {len(syms)} 只（起始 {args.start}，用于口径对齐重刷）",
                  flush=True)
        if args.limit:
            syms = syms[:args.limit]

        pacer = Pacer(args.delay, args.jitter, 5.0, 120.0, args.breaker)
        session = requests.Session()
        buf, ok, failed = [], 0, []
        t0 = time.time()
        for i, sym in enumerate(syms, 1):
            try:
                rows = fetch_history(session, sym, args.start)
                if rows:
                    buf.extend(rows)
                    ok += 1
                else:
                    failed.append(sym)
                pacer.ok()
            except CircuitOpen:
                raise
            except Exception as e:  # noqa: BLE001
                failed.append(sym)
                pacer.fail(f"{sym}: {e}")
            if len(buf) >= 40_000:
                c.executemany(
                    "INSERT OR REPLACE INTO fund_flow_daily(trade_date, symbol, "
                    "main_net, super_large_net, large_net, change_pct, turnover_rate, "
                    "amount) VALUES(?,?,?,?,?,?,NULL,NULL)", buf)
                c.commit()
                buf.clear()
            if i % 200 == 0:
                el = time.time() - t0
                print(f"  [{i}/{len(syms)}] 成功 {ok}，缓冲 {len(buf)}，"
                      f"耗时 {el:.0f}s，预计剩余 {el / i * (len(syms) - i):.0f}s",
                      flush=True)
            pacer.wait()
        if buf:
            c.executemany(
                "INSERT OR REPLACE INTO fund_flow_daily(trade_date, symbol, "
                "main_net, super_large_net, large_net, change_pct, turnover_rate, "
                "amount) VALUES(?,?,?,?,?,?,NULL,NULL)", buf)
            c.commit()
        print(f"完成：成功 {ok}，失败 {len(failed)}，耗时 {time.time() - t0:.0f}s",
              flush=True)
        if failed[:15]:
            print("失败样例:", failed[:15], flush=True)
        return 0
    finally:
        c.close()
        try:
            os.remove(lock)
        except OSError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
