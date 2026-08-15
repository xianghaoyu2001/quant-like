"""全市场逐日估值抓取（akshare 百度接口，免费、无需 token）。

baostock 被 IP 限流（全市场轰炸后单只也拉不动），改用 akshare 百度估值接口
（stock_zh_valuation_baidu），免费提供逐日 pe_ttm/pb_mrq，域名不同于被劫持的
东财节点。写入 daily_valuation 表（按 trade_date 对齐）。

实证（research/eval_valuation.py）：pb_mrq 低市净率价值效应模型级 +5% IC。

运行：python scripts/fetch_valuation.py [--start 2021-07-01] [--workers 3]
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from concurrent.futures import ThreadPoolExecutor, as_completed  # noqa: E402

import pandas as pd  # noqa: E402

from aiq.config import load_config  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402
from aiq.ml import registry  # noqa: E402


def fetch_valuation_akshare(symbol: str, start: str, end: str) -> pd.DataFrame:
    """akshare 百度接口逐日估值 → DataFrame(symbol, trade_date, pe_ttm, pb_mrq)。"""
    import akshare as ak

    def _one(indicator: str) -> pd.DataFrame:
        df = ak.stock_zh_valuation_baidu(symbol=symbol, indicator=indicator,
                                         period="全部")
        if df is None or df.empty or "date" not in df.columns or "value" not in df.columns:
            return pd.DataFrame(columns=["date", "value"])
        df = df.rename(columns={"date": "date", "value": "value"})
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        return df[(df["date"] >= start) & (df["date"] <= end)]

    pe = _one("市盈率(TTM)")
    pb = _one("市净率")
    if pe.empty and pb.empty:
        return pd.DataFrame()
    out = pd.DataFrame({"symbol": [symbol] * 0})
    if not pe.empty:
        pe = pe.rename(columns={"value": "pe_ttm"})
        out = pe
    if not pb.empty:
        pb = pb.rename(columns={"value": "pb_mrq"})
        out = pb if out.empty else out.merge(pb, on="date", how="outer")
    if out.empty:
        return pd.DataFrame()
    out["symbol"] = symbol
    out["trade_date"] = out["date"]
    return out[["symbol", "trade_date", "pe_ttm", "pb_mrq"]]


def fetch_turnover_sina(symbol: str, start: str, end: str) -> pd.DataFrame:
    """新浪日线接口 → 换手率 + 流通市值（close × outstanding_share）。

    P（2026-08-13 补数据）：换手率单因子 IC -0.072（已测最强之一），
    outstanding_share 可反推流通市值（补 fundamental.market_cap 全 NULL 的缺口）。
    返回 DataFrame(symbol, trade_date, turnover_rate, market_cap)。
    """
    import akshare as ak
    code = ("sh" if symbol.startswith("6") else "sz") + symbol
    df = ak.stock_zh_a_daily(symbol=code, start_date=start.replace("-", ""),
                             end_date=end.replace("-", ""), adjust="")
    if df is None or df.empty:
        return pd.DataFrame()
    n = len(df)
    # 一次性构造（避免对空 DataFrame 先赋标量再赋 Series 导致 symbol 列全 NaN）
    out = pd.DataFrame({
        "symbol": [symbol] * n,
        "trade_date": pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").to_numpy(),
        "turnover_rate": pd.to_numeric(df.get("turnover"), errors="coerce").to_numpy(),
    })
    # 流通市值 = 收盘价 × 流通股本（outstanding_share 单位：股）
    close = pd.to_numeric(df.get("close"), errors="coerce")
    shares = pd.to_numeric(df.get("outstanding_share"), errors="coerce")
    out["market_cap"] = (close * shares).where(shares.notna()).to_numpy()
    return out[(out["trade_date"] >= start) & (out["trade_date"] <= end)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2021-07-01")
    parser.add_argument("--end", default="")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--symbols", default="", help="逗号分隔；空=全市场")
    parser.add_argument("--turnover", action="store_true",
                        help="抓换手率+流通市值（新浪日线接口，慢）；默认只抓估值")
    args = parser.parse_args()

    cfg = load_config()
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = registry.current_data_version()
    end = args.end or time.strftime("%Y-%m-%d")

    if args.symbols:
        symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    else:
        symbols = [r["symbol"] for r in store.query(
            "SELECT symbol FROM daily_bar WHERE data_version=? GROUP BY symbol "
            "HAVING COUNT(*)>900", (dv,))]
    # 断点续传：按模式区分"已抓取"——估值模式跳过有 pe/pb 的 symbol，
    # 换手率模式跳过有 market_cap 的 symbol。两种模式共用 daily_valuation 表
    # 但填不同列，不能共用 done_syms（否则估值抓完后换手率全被跳过，反之亦然）。
    # P（2026-08-13 污染修复）：估值模式按 pe/pb 判断而非"有 symbol"——之前旧
    # upsert 覆盖把 160 只的 pe/pb 清成 NULL，按 symbol 判断会永久跳过、无法补回。
    if args.turnover:
        done_syms = {r["symbol"] for r in store.query(
            "SELECT DISTINCT symbol FROM daily_valuation "
            "WHERE data_version=? AND market_cap IS NOT NULL", (dv,))}
    else:
        done_syms = {r["symbol"] for r in store.query(
            "SELECT DISTINCT symbol FROM daily_valuation WHERE data_version=? "
            "AND (pe_ttm IS NOT NULL OR pb_mrq IS NOT NULL)", (dv,))}
    symbols = [s for s in symbols if s not in done_syms]
    mode = "换手率+市值" if args.turnover else "估值"
    print(f"抓取 {len(symbols)} 只{mode}（{args.start} ~ {end}，{args.workers} 线程，"
          f"已跳过 {len(done_syms)} 只）")

    done = 0
    total_rows = 0
    t0 = time.time()

    def _one(sym: str) -> int:
        for attempt in range(3):
            try:
                if args.turnover:
                    v = fetch_turnover_sina(sym, args.start, end)
                else:
                    v = fetch_valuation_akshare(sym, args.start, end)
                if v.empty:
                    return 0
                rows = v.where(v.notna(), None).to_dict("records")
                store.upsert_valuation(rows, dv)
                return len(rows)
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    print(f"  {sym} 失败（重试 3 次）: {repr(e)[:100]}", flush=True)
                    return 0
                time.sleep(1 + attempt)
        return 0

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futures = {ex.submit(_one, sym): sym for sym in symbols}
        for fut in as_completed(futures):
            total_rows += fut.result()
            done += 1
            if done % 100 == 0:
                print(f"进度 {done}/{len(symbols)}，累计 {total_rows} 行"
                      f"（{time.time()-t0:.0f}s）", flush=True)

    print(f"完成：{done} 只 / {total_rows} 行估值（{time.time()-t0:.0f}s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
