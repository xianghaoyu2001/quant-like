# -*- coding: utf-8 -*-
"""重建日线为**统一前复权**影子版本 `data_version='v2'`（2026-10-23）。

## 为什么

`daily_bar` 历史上混装两种复权基：2026-08 之前是东财**前复权**，之后降级到
新浪**不复权**（`sina_raw`）。实测后果（审计 A P0-2）：

- 2025 年起源切换 **55,145 次**（平均每 43 行一次）；
- 切换处 |跳变| p50=1.6% / p99=35% / max=20351%；
- |日收益|>21% 的 1,326 行中 **901 行（68%）** 落在切换点。

现有的 ±21% 守卫只保护**标签**，不保护**特征**——跳变行本身及其后 1~250 日的
回看类特征仍然失真。所以需要一份复权基一致的原始数据。

## 方案：影子版本，不动 v1

`upsert_bars` 的 `ON CONFLICT(symbol, trade_date, data_version)` + `WHERE
daily_bar.source = excluded.source` 让新源无法覆盖旧行——所以不能就地修。
改为写 `data_version='v2'`（来源 `baostock_qfq`，adjustflag=2 前复权）：

- v1 原样保留 → 一行配置（`paths.data_version` 或环境变量 `AIQ_DATA_VERSION`）
  即可回滚；
- 校验通过后再把 `paths.data_version` 切到 `v2`，然后重算特征 + 重训。

顺带把**停牌**与**涨跌停参考价**用 baostock 的权威字段做对（`tradestatus`/`isST`），
而不是靠"无量同价"启发式——v1 里 `suspended=1` 只有 27 行就是启发式失效的证据。

## 用法

    # 先小规模试跑 + 校验（强烈建议）
    python scripts/rebuild_bars_v2.py --limit 30 --workers 2 --dry-run
    python scripts/rebuild_bars_v2.py --limit 30 --workers 2

    # 全量（约 56 分钟 / 6 进程）
    python scripts/rebuild_bars_v2.py --workers 6

    # 校验 v1 vs v2
    python scripts/rebuild_bars_v2.py --verify

断点续跑：进度写在 `data/rebuild_v2_state.json`，重跑同一条命令即可。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

TARGET_VERSION = "v2"
SOURCE_TAG = "baostock_qfq"
STATE_NAME = "rebuild_v2_state.json"


# --------------------------------------------------------------------------
# 子进程 worker（baostock 连接不是线程安全的，必须按进程独立 login）
# --------------------------------------------------------------------------
def _fetch_one(symbol: str, start: str, end: str) -> list[dict]:
    """取单只股票的前复权日线（含 tradestatus/isST/preclose 用于停牌与涨跌停）。"""
    import baostock as bs

    from aiq.common.constants import price_limit_ratio
    from aiq.data.baostock_client import _bs_code, _ensure_login, reset_login

    code = _bs_code(symbol)
    fields = "date,open,high,low,close,preclose,volume,amount,tradestatus,isST"

    # 会话可能被服务端断开（Broken pipe / 10002007）：重置登录态并重试一次，
    # 而不是让整批任务从第一个断点起全部失败。
    rs = None
    for _attempt in range(2):
        _ensure_login()
        rs = bs.query_history_k_data_plus(
            code, fields=fields, start_date=str(start)[:10], end_date=str(end)[:10],
            frequency="d", adjustflag="2")      # 2 = 前复权
        if rs.error_code == "0":
            break
        if str(rs.error_code) in ("10002007", "10001001") or "网络" in str(rs.error_msg):
            import time as _t
            reset_login()
            _t.sleep(2.0)
            continue
        break
    if rs is None or rs.error_code != "0":
        raise RuntimeError(
            f"baostock {symbol}: {getattr(rs, 'error_code', '?')} "
            f"{getattr(rs, 'error_msg', '?')}")
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    if not rows:
        return []
    is_st = any(str(r[9]) == "1" for r in rows)
    ratio = price_limit_ratio(symbol, is_st=is_st)
    out = []
    for r in rows:
        d, o, h, low, c, pc, v, amt, ts, _st = r
        try:
            pc_f = float(pc) if pc else None
        except (TypeError, ValueError):
            pc_f = None
        # 停牌：baostock tradestatus == '0' 为停牌（权威字段，不靠启发式）
        susp = 1 if str(ts) == "0" else 0
        lu = round(pc_f * (1 + ratio), 2) if pc_f and not susp else None
        ld = round(pc_f * (1 - ratio), 2) if pc_f and not susp else None
        out.append({
            "symbol": symbol, "trade_date": d,
            "open": float(o) if o else None, "high": float(h) if h else None,
            "low": float(low) if low else None, "close": float(c) if c else None,
            "volume": float(v) if v else None, "amount": float(amt) if amt else None,
            "limit_up": lu, "limit_down": ld, "suspended": susp,
        })
    return out


def _worker_chunk(args: tuple[str, list[str], str, str, str, float]
                  ) -> tuple[list[str], int, list[str]]:
    """处理一个 symbol 分片，返回 (完成的 symbol, 写入行数, 失败信息)。

    每个标的之间强制 sleep `delay_s` —— 见 docs/FETCH_POLICY.md：高频拉取会让
    IP 进黑名单（实测 8 并发 2 分钟内被封，代价一整天不可用）。
    """
    import time as _time

    from aiq.data.sqlite_store import SqliteStore
    name, syms, start, end, db_path, delay_s = args
    store = SqliteStore(Path(db_path))
    done, n_rows, errs = [], 0, []
    for _i, sym in enumerate(syms):
        if _i and delay_s > 0:
            _time.sleep(delay_s)
        try:
            rows = _fetch_one(sym, start, end)
            if rows:
                store.upsert_bars(rows, TARGET_VERSION, source=SOURCE_TAG)
                n_rows += len(rows)
            done.append(sym)
        except Exception as e:  # noqa: BLE001
            errs.append(f"{sym}: {type(e).__name__}: {e}")
    return done, n_rows, errs


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default=None, help="默认取 v1 的最大交易日")
    # 见 docs/FETCH_POLICY.md：**默认单并发**。8 并发实测 2 分钟内被 baostock 封禁，
    # 3 并发也会累积风险；唯一安全区间是 1 并发 + 请求间隔 ≥1.5s。
    ap.add_argument("--workers", type=int, default=1,
                    help="并发 worker 数，默认 1（>2 会显著提高被封风险）")
    ap.add_argument("--delay-s", type=float, default=1.5,
                    help="同一 worker 内每只股票之间的间隔秒数，默认 1.5")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 只（试跑）")
    ap.add_argument("--verify", action="store_true", help="只做 v1 vs v2 校验")
    ap.add_argument("--dry-run", action="store_true", help="只取数不写库")
    args = ap.parse_args()

    from aiq.config import load_config
    from aiq.data.baostock_client import supports_symbol
    from aiq.data.sqlite_store import SqliteStore

    cfg = load_config()
    db_path = str(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    state_path = Path(cfg["paths"]["data_dir"]) / STATE_NAME
    store = SqliteStore(Path(db_path))

    v1_max = store.query_one("SELECT MAX(trade_date) mx FROM daily_bar WHERE data_version='v1'")
    end = args.end or (v1_max["mx"] if v1_max else "2026-10-22")
    print(f"DB: {db_path}\n目标版本: {TARGET_VERSION}（来源 {SOURCE_TAG}）  窗口 {args.start} ~ {end}")

    if args.verify:
        return _verify(store, end)

    # 候选 symbol：instrument 里 active 的 sh/sz（baostock 不支持北交所等）
    syms = [str(r["symbol"]) for r in store.query(
        "SELECT symbol FROM instrument WHERE status='active' ORDER BY symbol")]
    syms = [s for s in dict.fromkeys(syms) if supports_symbol(s) and s != "000300"]
    if args.limit:
        syms = syms[:args.limit]
    print(f"候选 {len(syms)} 只（已排除 baostock 不支持的代码）")

    state = {}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            state = {}
    done_set = set(state.get("done", []))
    todo = [s for s in syms if s not in done_set]
    print(f"已完成 {len(done_set)} 只，待处理 {len(todo)} 只")

    if args.dry_run:
        print("[dry-run] 只取前 3 只验证接口与字段，不写库")
        for s in todo[:3]:
            rows = _fetch_one(s, args.start, end)
            print(f"  {s}: {len(rows)} 行")
            if rows:
                print(f"    首行 {rows[0]}")
                print(f"    末行 {rows[-1]}")
                print(f"    停牌行 {sum(1 for r in rows if r['suspended'])} / "
                      f"涨跌停价非空 {sum(1 for r in rows if r['limit_up'])}")
        return 0

    n = max(1, int(args.workers))
    if n > 2:
        print(f"⚠️  workers={n} 超出安全区间（docs/FETCH_POLICY.md 规定 ≤1，>2 风险显著）。"
              f"实测 8 并发 2 分钟内被封禁一整天。建议 --workers 1。", flush=True)
    chunks = [todo[i::n] for i in range(n)]
    t0 = time.time()
    total_rows, errors = 0, []
    payloads = [(f"w{i}", c, args.start, end, db_path, max(0.0, args.delay_s))
                for i, c in enumerate(chunks) if c]
    with ProcessPoolExecutor(max_workers=len(payloads)) as ex:
        futs = {ex.submit(_worker_chunk, p): p[0] for p in payloads}
        for k, fut in enumerate(as_completed(futs), 1):
            done, rows, errs = fut.result()
            done_set.update(done)
            total_rows += rows
            errors.extend(errs)
            state["done"] = sorted(done_set)
            state_path.write_text(json.dumps(state, ensure_ascii=False),
                                  encoding="utf-8")
            el = time.time() - t0
            rate = len(done_set) / max(el, 1e-9)
            eta = (len(syms) - len(done_set)) / max(rate, 1e-9) / 60
            print(f"  分片 {k}/{len(payloads)} 完成：累计 {len(done_set)}/{len(syms)} 只，"
                  f"{total_rows:,} 行，{el/60:.1f} 分钟，ETA {eta:.0f} 分钟", flush=True)
    print(f"\n写入完成：{len(done_set)} 只 / {total_rows:,} 行，用时 {(time.time()-t0)/60:.1f} 分钟")
    if errors:
        print(f"失败 {len(errors)} 条（前 10）：")
        for e in errors[:10]:
            print("  ", e)
    print("\n下一步：python scripts/rebuild_bars_v2.py --verify")
    return 0


def _verify(store, end: str) -> int:
    """v1 vs v2 校验：覆盖、日收益一致性、|收益|>21% 行数、切换点连续性。"""
    import numpy as np
    import pandas as pd

    print("\n== 覆盖")
    for v in ("v1", TARGET_VERSION):
        r = store.query_one(
            "SELECT COUNT(*) n, COUNT(DISTINCT symbol) s, MIN(trade_date) a, "
            "MAX(trade_date) b FROM daily_bar WHERE data_version=?", (v,))
        print(f"  {v}: {r['n']:,} 行 / {r['s']} 只 / {r['a']} ~ {r['b']}")

    print("\n== 日收益一致性（重叠 (symbol, date)）")
    # ⚠️ 必须 ORDER BY：pct_change 按**行序**计算相邻差，乱序会造出假跳变
    # （2026-10-23 实测：漏 ORDER BY 时 v2 被误报 39 条 |收益|>21%，实际为 0）
    q = """SELECT v1.symbol, v1.trade_date, v1.close c1, v2.close c2
           FROM daily_bar v1 JOIN daily_bar v2
             ON v1.symbol=v2.symbol AND v1.trade_date=v2.trade_date
           WHERE v1.data_version='v1' AND v2.data_version=? AND v1.close>0 AND v2.close>0
           ORDER BY v1.symbol, v1.trade_date"""
    df = pd.DataFrame(store.query(q, (TARGET_VERSION,)))
    print(f"  重叠 {len(df):,} 行 / {df['symbol'].nunique()} 只")
    if df.empty:
        print("  !! 没有重叠数据，v2 可能没写入")
        return 1
    for c in ("c1", "c2"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["r1"] = df.groupby("symbol")["c1"].pct_change()
    df["r2"] = df.groupby("symbol")["c2"].pct_change()
    sub = df.dropna(subset=["r1", "r2"])
    corr = float(sub["r1"].corr(sub["r2"]))
    print(f"  日收益相关系数 = {corr:.6f}（应≈1.00000；偏低说明两版本日期错位）")

    # ---- 关键诊断 1：价格水平比值是否恒定（复权基是否真的不同） ----
    # 若 v1 与 v2 复权基相同，close_v1/close_v2 对同一只股票应恒定 ≈1（或恒定常数）。
    # 比值随时间漂移 = 两版本复权口径不同 = 重建有价值。
    df["ratio"] = df["c1"] / df["c2"]
    g = df.groupby("symbol")["ratio"]
    drift = (g.max() / g.min() - 1).abs().sort_values(ascending=False)
    print("\n== 价格比值漂移 max/min（同一只股票 内 c1/c2 的极差）")
    print(f"  中位 {float(drift.median()):.6f}   p90 {float(drift.quantile(0.9)):.6f}  "
          f"max {float(drift.iloc[0]):.6f}")
    for s_, v_ in drift.head(5).items():
        print(f"    {s_}: 漂移 {v_:.6f}")
    n_drift = int((drift > 0.01).sum())
    print(f"  漂移 >1% 的股票: {n_drift}/{len(drift)}"
          f"（>0 说明两版本复权口径确实不同，重建有意义）")

    # ---- 关键诊断 2：|日收益| 大跳变是否是"停牌跨期"造成的假跳变 ----
    # pct_change 按行相邻计算，跨停牌缺口会把多日累计涨跌算成"单日收益"。
    # 这里用 v2 的 suspended 标记区分：跳变行前一交易日是否停牌。
    try:
        susp = pd.DataFrame(store.query(
            "SELECT symbol, trade_date, suspended FROM daily_bar WHERE data_version=?",
            (TARGET_VERSION,)))
        susp_map = dict(zip(zip(susp["symbol"], susp["trade_date"]), susp["suspended"]))
    except Exception:  # noqa: BLE001
        susp_map = {}
    big = sub[sub["r2"].abs() > 0.21]
    n_after_susp = sum(1 for _, r in big.iterrows()
                       if susp_map.get((r["symbol"], r["trade_date"])) == 1)
    print(f"\n== |日收益|>21% 的 {len(big)} 行中，当日 v2 标记停牌的 {n_after_susp} 行")
    same_rows = int(((sub["r1"].abs() > 0.21) == (sub["r2"].abs() > 0.21)).sum())
    print(f"  v1/v2 跳变行一致率 {same_rows}/{len(sub)}"
          f"（若接近 100% 说明重建没有改变跳变）")
    for th in (0.21, 0.50):
        n1 = int((sub["r1"].abs() > th).sum())
        n2 = int((sub["r2"].abs() > th).sum())
        print(f"  |日收益|>{th:.0%}:  v1={n1:,}  v2={n2:,}")

    print("\n== 2026-08 源切换点连续性（v1 的病灶）")
    win = sub[(sub["trade_date"] >= "2026-07-25") & (sub["trade_date"] <= "2026-08-15")]
    if not win.empty:
        print(f"  窗口 {win['trade_date'].min()} ~ {win['trade_date'].max()}，{len(win):,} 行")
        print(f"  |日收益|>21%:  v1={int((win['r1'].abs()>0.21).sum())}  "
              f"v2={int((win['r2'].abs()>0.21).sum())}")

    print("\n== v2 停牌与涨跌停")
    r = store.query_one(
        "SELECT SUM(suspended) s, SUM(CASE WHEN limit_up IS NOT NULL THEN 1 ELSE 0 END) lu, "
        "COUNT(*) n FROM daily_bar WHERE data_version=?", (TARGET_VERSION,))
    print(f"  suspended=1: {r['s']} / {r['n']:,}；limit_up 非空 {r['lu']:,}")

    print("\n结论：若相关系数≈1 且 v2 的 |收益|>21% 行数显著更少 → 可用。")
    print("切换方式：config.yaml paths.data_version: \"v2\"（或环境变量 AIQ_DATA_VERSION=v2），"
          "然后**重算特征缓存 + 重训**。回滚：改回 v1。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
