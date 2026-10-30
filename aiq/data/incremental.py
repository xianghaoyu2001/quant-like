"""盘后增量更新：日线 / 财务 / 成分股维护。"""

from __future__ import annotations

import logging
from datetime import timedelta

import pandas as pd

from aiq.data.provider import DataProvider, EmQuoteProvider
from aiq.data.sqlite_store import SqliteStore
from aiq.common.calendar import is_trade_date as _cal_is_trade_date

logger = logging.getLogger(__name__)


def prune_snapshots(store: SqliteStore, retention_days: int = 5) -> int:
    """快照保留策略（P2-4.8）：保留最近 N 天全量盘中快照，更早的按日聚合
    归档到 snapshot_daily_agg（当日高/低/均/量），再删除明细。

    每 30 分钟全市场快照 ~5800 行/次，一年可膨胀 2000 万+ 行；
    历史盘中明细对回测/归因价值有限，日级聚合足够。
    """
    from aiq.common.timezone import now as tz_now
    cutoff = (tz_now() - pd.Timedelta(days=retention_days)).strftime("%Y-%m-%d")
    try:
        store.execute(
            "CREATE TABLE IF NOT EXISTS snapshot_daily_agg("
            "trade_date TEXT NOT NULL, symbol TEXT NOT NULL,"
            "open REAL, high REAL, low REAL, close REAL,"
            "avg_price REAL, volume REAL, amount REAL,"
            "n_snapshots INTEGER, PRIMARY KEY(trade_date, symbol))")
        # 聚合 cutoff 之前的数据
        rows = store.query(
            "SELECT substr(ts,1,10) AS d, symbol, price, volume, amount "
            "FROM realtime_snapshot WHERE substr(ts,1,10)<?", (cutoff,))
        if rows:
            df = pd.DataFrame(rows)
            # P（2026-08-07 HuntDataExec）：volume/amount 是当日累计值（东财 f5/f6），
            # 求和会把日量放大 N 倍（30 分钟周期约 16 倍）——改取 last（收盘快照
            # 的累计值即当日总量）
            agg = (df.groupby(["d", "symbol"]).agg(
                open=("price", "first"), high=("price", "max"),
                low=("price", "min"), close=("price", "last"),
                avg_price=("price", "mean"), volume=("volume", "last"),
                amount=("amount", "last"), n_snapshots=("price", "size"))
                .reset_index().rename(columns={"d": "trade_date"}))
            store.executemany(
                "INSERT OR REPLACE INTO snapshot_daily_agg("
                "trade_date, symbol, open, high, low, close, avg_price, "
                "volume, amount, n_snapshots) VALUES(?,?,?,?,?,?,?,?,?,?)",
                [(r["trade_date"], r["symbol"], r["open"], r["high"], r["low"],
                  r["close"], r["avg_price"], r["volume"], r["amount"],
                  int(r["n_snapshots"])) for r in agg.to_dict("records")])
        store.execute(
            "DELETE FROM realtime_snapshot WHERE substr(ts,1,10)<?", (cutoff,))
        return len(rows)
    except Exception as e:  # noqa: BLE001
        logger.warning("快照清理失败（不阻塞更新）: %s", e)
        return 0


def _prev_trade_date(d: str) -> str:
    """向前找最近一个交易日（不含 d 本身，最多回退 15 天）。"""
    from datetime import datetime as _dt
    cur = _dt.strptime(str(d), "%Y-%m-%d").date()
    for _ in range(15):
        cur = cur - timedelta(days=1)
        if _cal_is_trade_date(cur):
            return cur.isoformat()
    return str(d)


# ---------------------------------------------------------------------------
# 轮转工具的纯函数（A3/A5，2026-10-27 t1 数据审计）
# ---------------------------------------------------------------------------
def _rotation_batches(symbols: list[str], parts: int) -> list[list[str]]:
    """A5：把股票均分成 parts 批，且**跨板块交错**（按排序下标取模）。

    旧实现 `supported[lo:hi]` 是排序后的**连续区块**——一次轮转只覆盖相邻代码段，
    于是 000/300/688 等板块成块缺失、成块恢复。生产实证（2026-10-26 daily_bar）：
    amount 覆盖率按板块分裂为 100% / 30% / 0%，导致 amount 系特征在实盘带板块偏置。
    改为 round-robin：每个板块内部都均匀分到各批，任一天的各批在板块维度的分布
    与全市场一致（稳定、确定性、无需随机哈希）。
    """
    parts = max(1, int(parts))
    out: list[list[str]] = [[] for _ in range(parts)]
    for i, sym in enumerate(sorted(str(s) for s in symbols)):
        out[i % parts].append(sym)
    return out


def _rotation_window(today: str, last_qfq: str | None, first_raw: str | None,
                     *, lookback_days: int = 12, qfq_backfill_days: int = 90,
                     max_days: int = 400) -> tuple[str, int]:
    """A3：按**该股票自己的复权状态**决定回补窗口（返回 (起始日, 自然日数)）。

    问题（审计 P1-1）：旧实现固定回补最近 `lookback_days`（12）个自然日。
    2026-08-07 东财断供后日更主体变成 `sina_raw`（不复权），轮转每天只改写
    "最近 12 天"，于是 **08-10..10-11 的未复权行永久残留**（05 天一轮转后再也
    覆盖不到），v1 与单源 qfq 的 v2 对照：2026 年 |日收益|>21% 274 行 vs 10 行。

    新规则（逐股票，非固定窗口）：
      * 既找到"最早未复权行"又找到"最后前复权行" → 从两者**较早者**开始
        （把整段混装一次转干净）；
      * 只有未复权行（从未轮转过） → 从最早未复权行开始；
      * 只有前复权行（已收敛） → 至少回补 `qfq_backfill_days`（默认 90）天，
        用于除权后 baostock 会重写整段前复权价的再调整；
      * 两者都没有（新库/无数据） → `qfq_backfill_days` 天兜底。
      窗口再与 `lookback_days`（至少 12 天的新鲜窗口）取更早者，并用
      `max_days`（400 天）封顶，避免一次拖太久/打爆配额。
    """
    t = pd.Timestamp(str(today)[:10])
    try:
        lb = max(1, int(lookback_days))
    except (TypeError, ValueError):
        lb = 12
    try:
        qb = max(1, int(qfq_backfill_days))
    except (TypeError, ValueError):
        qb = 90
    try:
        cap = max(1, int(max_days))
    except (TypeError, ValueError):
        cap = 400

    def _ts(v):
        if not v:
            return None
        try:
            return pd.Timestamp(str(v)[:10])
        except (TypeError, ValueError):
            return None

    _lq, _fr = _ts(last_qfq), _ts(first_raw)
    if _lq is not None and _fr is not None:
        anchor = min(_lq, _fr)      # 混装：从最早未复权行开始，一次转干净
    elif _fr is not None:
        anchor = _fr                # 从未轮转过：从最早未复权行开始
    elif _lq is not None:
        # 已收敛（只有 qfq）：至少回补 qfq_backfill_days 天，覆盖除权后
        # baostock 会整段重写前复权价的再调整窗口。
        anchor = min(_lq, t - pd.Timedelta(days=qb))
    else:
        anchor = t - pd.Timedelta(days=qb)   # 无数据：配置兜底
    # 近期再调整：至少覆盖最近 lb 天（旧行为下限，防除权后整段 qfq 价漂移）
    start = min(anchor, t - pd.Timedelta(days=lb))
    # 上限 max_days
    start = max(start, t - pd.Timedelta(days=cap))
    days = int((t - start).days)
    return start.strftime("%Y-%m-%d"), days


def _rotation_anchors(store: SqliteStore, data_version: str,
                      symbols: list[str], start_floor: str,
                      chunk: int = 800) -> dict[str, tuple[str | None, str | None]]:
    """A3：批量查每只股票窗口内的 (last_qfq, first_raw)。

    一条 SQL 覆盖整批（分批防 SQLite 变量上限 999）。返回
    {symbol: (最后前复权日, 最早未复权日)}，缺失为 None。
    """
    from aiq.data.sqlite_store import ADJUSTED_SOURCES, RAW_SOURCES
    if not symbols:
        return {}
    adj = ",".join(f"'{s}'" for s in sorted(ADJUSTED_SOURCES))
    raw = ",".join(f"'{s}'" for s in sorted(RAW_SOURCES))
    out: dict[str, tuple[str | None, str | None]] = {}
    syms = [str(s) for s in symbols]
    for i in range(0, len(syms), chunk):
        cs = syms[i:i + chunk]
        ph = ",".join("?" * len(cs))
        sql = (
            "SELECT symbol, "
            f"MAX(CASE WHEN source IN ({adj}) THEN trade_date END) AS last_qfq, "
            f"MIN(CASE WHEN source IN ({raw}) THEN trade_date END) AS first_raw "
            "FROM daily_bar WHERE data_version=? AND trade_date>=? "
            f"AND symbol IN ({ph}) GROUP BY symbol")
        try:
            rows = store.query(sql, [data_version, str(start_floor)[:10], *cs])
        except Exception as e:  # noqa: BLE001
            logger.warning("轮转窗口锚点查询失败（退回固定窗口）: %s", e)
            return {}
        for r in rows:
            out[str(r["symbol"])] = (
                (str(r["last_qfq"])[:10] if r.get("last_qfq") else None),
                (str(r["first_raw"])[:10] if r.get("first_raw") else None))
    return out


def backfill_valuation_baostock(store, data_version, date=None, symbols=None):
    """用 baostock 补当日估值（**东财快照失败时的兜底通道**，2026-10-27）。

    ## 为什么需要

    `update_valuation_snapshot` 的唯一数据源是 `EmQuoteProvider().spot_snapshot()`
    （东财）。东财在本机长期不通 → `daily_valuation` 自 10-23 起断供、10-26/10-27
    整日 0 行 → `f_turnover`/`f_market_cap_log`（主 seed gain 21.83%）只能用旧值填充。
    baostock 已恢复且**当日盘后就有数据**，作为兜底源完全够用。

    ## 口径（关键，踩过坑）

    * baostock 的 `turn` 是**百分数**（0.79 = 0.79%）。`daily_valuation.turnover_rate`
      历史是**小数**（0.0079）。**必须 /100** —— 2026-10-27 就是因为混用这两种口径，
      实盘 turnover 与训练差 100 倍，压低 8-9 月 IC 约 0.077。
    * `market_cap` = `close × 流通股本`；股本取**最近一个 volume+turnover 齐全的
      历史日**反推（`volume / (turn/100)`），比用当日低换手率反推稳。
    * `pe/pb/ps` 用 baostock 值；baostock 用 0 表示"不适用" → 转 None。
    * 亏损股 peTTM 为负是**有效信息**，保留。

    网络访问全部走 `aiq.data.baostock_client._query_df`（单锁 + 登录预算 + 黑名单硬停）。
    """
    from aiq.common.timezone import now as tz_now
    today = date or tz_now().strftime("%Y-%m-%d")
    try:
        from aiq.data import baostock_client as bc
        from aiq.data.rate_guard import DataProviderBanned
    except Exception as e:  # noqa: BLE001
        logger.warning("baostock 兜底不可用（导入失败）: %s", e)
        return 0

    if symbols is None:
        symbols = [str(r["symbol"]).zfill(6) for r in store.query(
            "SELECT DISTINCT symbol FROM daily_bar WHERE data_version=? "
            "AND trade_date=?", (data_version, today))]
    symbols = [s for s in symbols if bc.supports_symbol(s)]
    if not symbols:
        logger.warning("baostock 估值兜底：%s 无标的（daily_bar 未就绪？）", today)
        return 0

    # 流通股本：取最近一个有 volume+turnover 的历史日反推
    base = store.query_one(
        "SELECT MAX(v.trade_date) d FROM daily_valuation v WHERE v.data_version=? "
        "AND v.market_cap IS NOT NULL AND v.turnover_rate > 0 AND v.trade_date < ?",
        (data_version, today))
    base_day = (base or {}).get("d")
    shares = {}
    if base_day:
        for r in store.query(
                "SELECT b.symbol, b.volume, v.turnover_rate FROM daily_bar b "
                "JOIN daily_valuation v ON v.symbol=b.symbol "
                "AND v.trade_date=b.trade_date AND v.data_version=b.data_version "
                "WHERE b.data_version=? AND b.trade_date=? AND b.volume>0 "
                "AND v.turnover_rate>0", (data_version, base_day)):
            try:
                shares[str(r["symbol"])] = float(r["volume"]) / float(r["turnover_rate"])
            except Exception:  # noqa: BLE001
                pass
    logger.info("baostock 估值兜底：股本基准日 %s，覆盖 %d 只", base_day, len(shares))

    import baostock as bs
    rows = []
    n_err = 0
    for i, sym in enumerate(symbols, 1):
        try:
            df = bc._query_df(bs.query_history_k_data_plus,
                              code=bc._bs_code(sym),
                              fields="date,close,peTTM,pbMRQ,psTTM,turn",
                              start_date=today, end_date=today,
                              frequency="d", adjustflag="3")
        except DataProviderBanned as e:
            logger.error("baostock 估值兜底被拉黑，立即停止：%s", e)
            break
        except Exception as e:  # noqa: BLE001
            n_err += 1
            if n_err <= 3:
                logger.warning("baostock 估值 %s 失败: %s", sym, str(e)[:80])
            continue
        if df is None or df.empty:
            continue
        row = df.iloc[0]

        def _f(x):
            try:
                v = float(x)
                return v if v == v else None
            except (TypeError, ValueError):
                return None

        close = _f(row.get("close"))
        turn_pct = _f(row.get("turn"))
        turn_dec = (turn_pct / 100.0) if turn_pct is not None else None
        mc = (float(shares[sym]) * close) if (close and sym in shares) else None
        pe, pb, ps_ = _f(row.get("peTTM")), _f(row.get("pbMRQ")), _f(row.get("psTTM"))
        if pe == 0.0:
            pe = None
        if pb == 0.0:
            pb = None
        if ps_ == 0.0:
            ps_ = None
        rows.append({"symbol": sym, "trade_date": today,
                     "pe_ttm": pe, "pb_mrq": pb, "ps_ttm": ps_,
                     "turnover_rate": turn_dec, "market_cap": mc})
        if i % 500 == 0:
            logger.info("baostock 估值兜底进度 %d/%d", i, len(symbols))
    if rows:
        store.upsert_valuation(rows, data_version)
        logger.info("baostock 估值兜底写入 %d 行（%s）", len(rows), today)
    return len(rows)



def update_valuation_snapshot(store: SqliteStore, data_version: str,
                              date: str | None = None,
                              snapshot: pd.DataFrame | None = None) -> int:
    """盘后用全市场快照增量写 daily_valuation 当日行（M3，2026-08-16）。

    只写口径与历史回填一致的列：pb_mrq（f23 市净率 MRQ）、turnover_rate
    （f8 换手率）、market_cap（f21 流通市值——与新浪回填 close×outstanding
    同口径）。pe_ttm/ps_ttm（百度源）**不写**：快照 f9 是动态市盈率、口径
    不同，混写会漂移特征分布；由 scripts/fetch_valuation.py 周期回补 +
    check_valuation_freshness 新鲜度自检兜底。历史断供（手动忘跑回补）时
    这三列仍逐日新鲜，f_pe_ttm 走 ffill。
    """
    from aiq.common.timezone import now as tz_now
    today = date or tz_now().strftime("%Y-%m-%d")
    if snapshot is None:
        try:
            snapshot = EmQuoteProvider().spot_snapshot()
        except Exception as e:  # noqa: BLE001
            logger.error("估值快照抓取失败（当日 daily_valuation 不会写入）: %s —— f_turnover/f_market_cap_log 将整列 NaN", e)
            # 2026-10-27 04:00（Codex B）：**采集失败必须可见**
            # 旧实现 warning 后 return 0 → 调度器认为本步完成 → daily_valuation
            # 自 10-23 起静默断供、10-26 整日 0 行，f_turnover/f_market_cap_log
            # （主 seed gain 21.83%）全 NaN 多日无人发现。
            try:
                store.execute("CREATE TABLE IF NOT EXISTS meta("
                         "key TEXT PRIMARY KEY, value TEXT)")
                store.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)",
                    (f"valuation_snapshot_fail:{today}",
                     f"{tz_now().isoformat()}|{type(e).__name__}:{str(e)[:180]}"))
            except Exception:  # noqa: BLE001
                pass
            # 2026-10-30 修复：东财被墙时先走 provider 实时快照（新浪/腾讯兜底，
            # 字段 symbol/turnover_rate(百分数)/market_cap/pe/pb）。
            try:
                from aiq.data.provider import DataProvider
                _snap = DataProvider().spot_snapshot()
                if _snap is not None and not _snap.empty:
                    _rows = []
                    for _, _r in _snap.iterrows():
                        _sym = str(_r.get("symbol", "")).zfill(6)
                        if not _sym:
                            continue
                        try:
                            _tr = float(_r.get("turnover_rate"))
                            _tr = _tr / 100.0 if _tr > 0 else None   # 腾讯/新浪为百分数
                        except Exception:  # noqa: BLE001
                            _tr = None
                        _mc = _r.get("market_cap")
                        if _mc is None or (isinstance(_mc, float) and _mc != _mc):
                            _mc = _r.get("float_cap")
                        _pe = _r.get("pe")
                        _rows.append({"symbol": _sym, "trade_date": today,
                                      "pe_ttm": _pe if (_pe is not None and float(_pe) > 0) else None,
                                      "pb_mrq": _r.get("pb"), "ps_ttm": None,
                                      "turnover_rate": _tr, "market_cap": _mc})
                    if _rows:
                        store.upsert_valuation(_rows, data_version)
                        logger.info("估值快照增量（provider 兜底）%d 行（%s，换手/市值）", len(_rows), today)
                        return len(_rows)
            except Exception as _pe2:  # noqa: BLE001
                logger.warning("provider 估值兜底失败: %s", str(_pe2)[:120])
            logger.warning("东财快照失败 → 尝试 baostock 兜底")
            try:
                _n = backfill_valuation_baostock(store, data_version, today)
                if _n:
                    logger.info("baostock 兜底成功：写入 %d 行估值", _n)
                    return _n
            except Exception as _be:  # noqa: BLE001
                logger.error("baostock 兜底也失败: %s", str(_be)[:150])
            return 0
    if snapshot is None or snapshot.empty:
        logger.error("估值快照为空（当日 daily_valuation 不会写入）")
        try:
            store.execute("CREATE TABLE IF NOT EXISTS meta("
                     "key TEXT PRIMARY KEY, value TEXT)")
            store.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)",
                (f"valuation_snapshot_fail:{today}",
                 f"{tz_now().isoformat()}|empty_snapshot"))
        except Exception:  # noqa: BLE001
            pass
        return 0
    rows = []
    for _, r in snapshot.iterrows():
        sym = str(r.get("symbol", "")).zfill(6)
        if not sym:
            continue
        rows.append({
            "symbol": sym, "trade_date": today,
            "pe_ttm": None, "pb_mrq": r.get("pb"), "ps_ttm": None,
            "turnover_rate": r.get("turnover_rate"),
            "market_cap": r.get("float_cap"),
        })
    store.upsert_valuation(rows, data_version)
    logger.info("估值快照增量 %d 行（%s，pb/换手/流通市值）", len(rows), today)
    return len(rows)


def check_valuation_freshness(store: SqliteStore, data_version: str,
                              max_stale_days: int = 21,
                              today: str | None = None) -> tuple[bool, str]:
    """逐日估值新鲜度自检：以**最近交易日**为基准，分别看 pe 与换手/市值两族列。

    返回 (fresh, message)。过期意味着 f_pe_ttm/f_ps_ttm 特征长期 ffill 旧值 ——
    推理分布漂移而系统无感知（HANDOFF P2 的静默失效场景）。

    P（2026-10-23 A 审计 P0-3）：原实现有两个盲点，实测都被踩中：
      1. **基准取 wall-clock 今天**，而库里存在 632 个非交易日的"幻影行"
         （历史遗留 780,080 行，来源于当时未做交易日过滤的估值回补）。只要幻影行
         的日期够新，`MAX(trade_date)` 就会落在周末，把真实断供掩盖 —— 实测
         2026-09-22 起换手率/市值已断供，自检仍报"2 天前，正常"。
      2. **只查 pe_ttm**，`turnover_rate`/`market_cap`（另一条写入路径：每日快照）
         断供时不报警。
    修正：基准改为 `daily_bar` 里的最近交易日（不看 wall-clock，也不看非交易日行），
    并对两族列分别判定；`today` 参数保留（测试注入 / 模拟"如果今天是 T"）。
    """
    from aiq.common.timezone import now as tz_now
    today = today or tz_now().strftime("%Y-%m-%d")
    last_td = (store.query_one(
        "SELECT MAX(trade_date) AS d FROM daily_bar WHERE trade_date<=?", (today,)) or {}
    ).get("d")
    # P2-3（2026-10-25 审查，已复核·证实）：旧实现这条查询带
    # `SUM(turnover_rate IS NOT NULL)`，对 666 万行**全表 SCAN 实测 8,227ms**，
    # 且 SqliteStore 是单连接 + RLock → 期间同进程所有读写排队。
    # 而那个 SUM 的返回值**从未被使用**（换手率/市值另有下方 @trade_date 的受限
    # 查询判定）。去掉它，并配合部分索引 idx_daily_val_pe_date 让 MAX 走索引。
    row = store.query_one(
        "SELECT MAX(trade_date) AS mx FROM daily_valuation "
        "WHERE data_version=? AND pe_ttm IS NOT NULL", (data_version,))
    mx = (row or {}).get("mx")
    if not mx:
        return False, "daily_valuation 无 pe_ttm 数据（从未回补）"
    # 只认交易日：如果 MAX 落在非交易日（幻影行），退到最近的交易日
    if last_td and str(mx) > str(last_td):
        row2 = store.query_one(
            "SELECT MAX(trade_date) AS mx FROM daily_valuation WHERE data_version=? "
            "AND pe_ttm IS NOT NULL AND trade_date<=?", (data_version, last_td))
        real = (row2 or {}).get("mx")
        if real:
            mx = real
    stale_days = (pd.Timestamp(today) - pd.Timestamp(str(mx))).days
    msg = f"pe_ttm 最新 {mx}（{stale_days} 天前，基准=最近交易日 {last_td}）"
    if stale_days > max_stale_days:
        return False, msg + f"，超过 {max_stale_days} 天——请运行 scripts/fetch_valuation.py 回补"
    # 换手率/市值族（每日快照路径）单独判定：与 pe 同一天就该有值
    # 换手率/市值族（每日快照路径）单独判定：与 pe 同一天就该有值
    #
    # 2026-10-27 修复（Codex 联合验收 P1-1，**0/0 被判正常**）：
    # 旧实现 `if tot and n < tot * 0.5` —— 当该交易日**一行都没有**（tot=0）
    # 时条件短路为 False → 直接 return True。实测 today=2026-10-27 返回 true，
    # 而 2026-10-26 换手/市值是 0/0 行。**日期新不等于全市场覆盖新。**
    # 另外旧实现只统计 turnover_rate，不能证明 market_cap 健康 —— 现分字段校验。
    if last_td:
        _checks = []
        for _col, _label in (("turnover_rate", "换手率"),
                             ("market_cap", "市值")):
            _r = store.query_one(
                f"SELECT COUNT({_col}) AS n, COUNT(*) AS tot "
                "FROM daily_valuation WHERE data_version=? AND trade_date=?",
                (data_version, last_td))
            _checks.append((_label, int((_r or {}).get("n") or 0),
                            int((_r or {}).get("tot") or 0)))
        for _label, _n, _tot in _checks:
            if _tot == 0:
                return False, (
                    msg + f"；**最近交易日 {last_td} 的 daily_valuation 整日 0 行**"
                    f"（{_label} 全缺，f_turnover/f_market_cap_log 将全 NaN —— "
                    f"日期新不等于覆盖新）")
            if _n < _tot * 0.5:
                return False, (
                    msg + f"；最近交易日 {last_td} 的{_label}仅 {_n}/{_tot} 行"
                    f"（每日快照路径断供，f_turnover/f_market_cap_log 将 NaN）")
        msg += ("；" + "、".join(f"{lb} {n}/{tt}" for lb, n, tt in _checks)
                + f" 行（{last_td}）")
    return True, msg


def _fetch_realtime_valuation() -> dict[str, dict]:
    """东财实时估值（pe/pb/总市值/流通市值/换手率），一次性拉全市场。

    失败或网络不可达时返回空 dict，写入端保持 None（不改变原有行为）。
    注意：这是"当前时点"估值，近似填入报告期财务行，使 f_pe / f_pb /
    f_market_cap_log 特征在训练中可物化（真实时点估值逐日覆盖后更准确）。
    """
    try:
        snap = EmQuoteProvider().spot_snapshot()
    except Exception as e:  # noqa: BLE001
        logger.warning("实时估值快照失败，pe/pb/market_cap 保持 None: %s", e)
        return {}
    out: dict[str, dict] = {}
    for _, r in snap.iterrows():
        sym = str(r.get("symbol", "")).zfill(6)
        out[sym] = {
            "pe": r.get("pe"), "pb": r.get("pb"),
            # P（2026-08-07 HuntDataExec）：total_cap 语义=总市值，原写 float_cap
            # （f21 流通市值）→ 流通市值冒充总市值沉淀脏数据
            "market_cap": r.get("market_cap"), "total_cap": r.get("market_cap"),
            "turnover_rate": r.get("turnover_rate"),
        }
    return out


def derive_suspended_series(volume, open_, close) -> pd.Series:
    """停牌判定（**唯一实现**）：无量 + 开收同价。

    P（2026-10-23 A 审计 P1-1）：停牌推导原来在生产链路上有 4 处各写一套
    （`_normalize_bars` / `scripts/backfill_suspension.py` / `scripts/fetch_daily_
    baostock.py` 硬编码 0 / `pipeline/stages/paper.py` 用快照 change_pct 另算），
    口径互不一致 —— 真实停牌 7,648 行里 7,636 行 `suspended` 仍是 0。本函数是
    写路径上的唯一实现；维护脚本用等价 SQL 谓词
    `(volume IS NULL OR volume<=0) AND open=close`，两者由
    `tests/test_suspension_backfill.py` 断言逐格一致。

    NaN 语义对齐 SQL：任一侧为 NULL/NaN 时 `open==close` 为假，与 SQL 三值逻辑一致。
    """
    def _num(x) -> pd.Series:
        s = x if isinstance(x, pd.Series) else pd.Series(x)
        return pd.to_numeric(s, errors="coerce")

    vol, o, c = _num(volume), _num(open_), _num(close)
    same_price = o == c
    return ((vol.isna() | (vol <= 0)) & same_price).astype(int)


def _normalize_bars(df: pd.DataFrame,
                    prev_close: dict[str, float | None] | None = None,
                    st_symbols: set[str] | None = None) -> pd.DataFrame:
    """写入前的统一归一化（P0-3）：补齐涨跌停价与停牌标记。

    不同数据源（东财/新浪/腾讯）对 limit_up/limit_down/suspended 的覆盖
    不一致——东财/腾讯路径完全没有这些列。统一按昨收×(1±幅度) 推导
    涨跌停参考价，并按"无量+开收同价"推导停牌。

    P（2026-08-16 重写，涨跌停参考价三处根因修复）：
    1. prev_close：增量窗口首根的昨收从库内取（调用方传入）——窗口内
       shift 的首根是 NaN，upsert 会把库中该日正确的参考价覆盖成 NULL
       （每次盘后更新后最新交易日涨跌停价全 NULL 的根因）。
    2. 先 _drop_polluted 再推导——污染行的 close 不作为次日 prev。
    3. 区间自校验：推导参考价必须 bracket 当日 [low, high]；不 bracket
       （前复权价推导在除权日失真、新股上市前 5 日无涨跌幅限制等）→
       置 NaN（未知），绝不下发一个可证伪的错误参考价。NaN 在
       upsert_bars 侧不覆盖库内已有值。
    """
    from aiq.common.constants import price_limit_ratio
    prev_close = prev_close or {}
    st_symbols = st_symbols or set()
    out = _drop_polluted(df)
    if out is None or out.empty:
        return out
    for sym, g in out.groupby("symbol", sort=False):
        ratio = price_limit_ratio(str(sym), is_st=str(sym) in st_symbols)
        g = g.sort_values("trade_date")
        prev = pd.to_numeric(g["close"], errors="coerce").shift(1)
        _pc = prev_close.get(str(sym))
        if _pc is not None and pd.isna(prev.iloc[0]):
            prev.iloc[0] = float(_pc)
        if "limit_up" not in g.columns or g["limit_up"].isna().all():
            out.loc[g.index, "limit_up"] = (prev * (1 + ratio)).round(2)
        if "limit_down" not in g.columns or g["limit_down"].isna().all():
            out.loc[g.index, "limit_down"] = (prev * (1 - ratio)).round(2)
        # 区间自校验：high 高过涨停参考 / low 低于跌停参考 → 参考价可证伪
        # （复权失真/新股无限制期），置 NaN
        _hi = pd.to_numeric(g.get("high"), errors="coerce")
        _lo = pd.to_numeric(g.get("low"), errors="coerce")
        _lu = pd.to_numeric(out.loc[g.index, "limit_up"], errors="coerce")
        _ld = pd.to_numeric(out.loc[g.index, "limit_down"], errors="coerce")
        _bad_ref = (_hi > _lu + 0.01) | (_lo < _ld - 0.01)
        if bool(_bad_ref.any()):
            out.loc[g.index[_bad_ref.fillna(False)], ["limit_up", "limit_down"]] = None
        if "suspended" not in g.columns:
            out.loc[g.index, "suspended"] = derive_suspended_series(
                g.get("volume"), g.get("open"), g.get("close"))
    return out


def _drop_polluted(df: pd.DataFrame) -> pd.DataFrame:
    """剔除绝对污染行（指数覆盖/错误价格级：|收益|>1000% 或价格≤0）。

    兼容无 symbol 列的单只 bars（测试/部分调用方）；无 symbol 时按全表 shift。
    P（2026-08-16 阈值修正）：原阈值 100% 会误删复牌真实暴涨（000670 +488%）
    并链式断裂序列——与注释声明"保留"矛盾。10%~1000% 的跳变（复牌/除权/
    错误但可 winsorize 的行）保留，由特征侧 clip ±3 与标签侧防护兜底；
    只有 10 倍量级的绝对垃圾才物理删除。
    P（链式误删修复）：收益参照 = 最近一个"未被判定为污染"的收盘
    （迭代至收敛）——原实现 prev 取 shift(1)，垃圾行会把它后面的好行
    一起判死（prev=0/垃圾价 → 收益 inf/爆表 → 连锁删除）。
    """
    if df is None or df.empty or "close" not in df.columns:
        return df
    has_sym = "symbol" in df.columns
    out = df.copy()
    if has_sym:
        out = out.sort_values(["symbol", "trade_date"])
    else:
        out = out.sort_values("trade_date")
    close = pd.to_numeric(out["close"], errors="coerce")
    bad = close.isna() | (close <= 0)
    grp = out["symbol"] if has_sym else None
    for _ in range(4):
        good = close.where(~bad)
        if grp is not None:
            prev_ref = good.groupby(grp).ffill().groupby(grp).shift(1)
        else:
            prev_ref = good.ffill().shift(1)
        ret = (close / prev_ref - 1.0).abs()
        new_bad = bad | (prev_ref.notna() & (ret > 10.0))
        if new_bad.equals(bad):
            break
        bad = new_bad
    if bool(bad.any()):
        logger.warning("清洗绝对污染行 %d 条（|收益|>1000%% 或价格≤0）", int(bad.sum()))
        out = out[~bad]
    return out


def rotate_daily_bars_qfq(store: SqliteStore, today: str, *,
                          parts: int = 5, lookback_days: int = 12,
                          qfq_backfill_days: int | None = None,
                          delay_s: float = 0.0, symbols: list[str] | None = None,
                          data_version: str | None = None,
                          source: str = "baostock_qfq") -> dict:
    """把日线**逐步收敛到前复权**：每天用 baostock 前复权重写 1/parts 市场。

    为什么需要（A 审计 P0-2）：2026-08-07 东财封锁后，日更主力源变成新浪直连
    `sina_raw`（**不复权**）——每天约 5,520 行不复权价，与 ≤08-06 的前复权价混在
    同一条 close 序列里。实测两版同 (symbol,date) 收盘价比值 **15% ≠ 1、最大 1.023**：
    这是 1~2.3% 的"水平漂移"，`|日收益|>21%` 指标**看不到**它（09-30 当天仅 1 行），
    但它把跨 2026-09-30 的多日收益/均线/分位特征整体平移。

    做法与资金流轮转同构（已验证）：
    - 每天只碰 1/parts（约 1,107 只，实测 baostock 12 日窗口 ~0.24 s/只 ≈ **4.4 分钟**）；
    - 每批回补 `lookback_days` 个自然日（≥8 个交易日）→ 5 天后"过去 5 个交易日的所有
      股票"都已是前复权，之后每天新行也会在下一次轮转被覆盖；
    - 写入 source=`baostock_qfq`；配合 `upsert_bars` 的「调整版优先」闸门，
      **一旦某行变成前复权，之后再来的 `sina_raw` 就覆盖不了它**；
    - 游标存 `app_state['bars_rotate_idx']`（跨进程、崩溃可续），失败只记日志并继续。

    不可覆盖的例外：**北交所 331 只**（430/83x/87x/920）—— baostock 只接受 sh./sz.，
    腾讯对 bj 代码也返回空（2026-10-23 实测），东财封锁 → 当前网络下没有可用的前复权源，
    只能继续留 `sina_raw`。这些代码显式跳过并计数，不静默。北交所不在 `universe.boards`，
    属休眠数据。

    A3（2026-10-27 t1 数据审计 P1-1）：回补窗口**逐股票**决定，不再固定 12 天。
    旧实现每天只改写"最近 12 个自然日"，而 08-07 东财断供后未复权行覆盖了
    08-10..10-11 一长段——轮转一旦错过就**永远不会再覆盖**（v1 与单源 qfq 的
    v2 对照：2026 年 |日收益|>21% 274 行 vs 10 行）。现在按每只股票
    "最后一条前复权行 / 最早一条未复权行" 取较早者作为窗口起点（见
    _rotation_window），把整段混装一次转干净；窗口用 data.qfq_backfill_days
    （默认 90）兜底、400 天封顶。

    A5（2026-10-27 t1 数据审计 P1-3）：批次**跨板块交错**（见 _rotation_batches）。
    旧实现是排序后的连续区块 → 000/300/688 等整块板块同时缺 amount（生产实证
    2026-10-26 amount 覆盖率按板块 0%/30%/100% 分裂），amount 系特征带板块偏置。

    返回统计 dict（part/symbols/rows/failed/skipped_unsupported/window_min 等）。
    """
    from aiq.common.timezone import now as tz_now
    from aiq.data.baostock_client import fetch_daily as _bs_daily
    from aiq.data.baostock_client import supports_symbol

    dv = data_version or _current_data_version()
    stats = {"parts": parts, "part": None, "symbols": 0, "rows": 0, "failed": 0,
             "skipped_unsupported": 0, "source": source}
    if symbols is None:
        symbols = [r["symbol"] for r in store.query(
            "SELECT symbol FROM instrument WHERE status='active' "
            "AND symbol != '000300' ORDER BY symbol")]
    if not symbols:
        return stats
    supported = [s for s in symbols if supports_symbol(s)]
    stats["skipped_unsupported"] = len(symbols) - len(supported)
    if not supported:
        return stats
    cur = store.query_one("SELECT v FROM app_state WHERE k='bars_rotate_idx'") or {}
    try:
        idx = int(cur.get("v") or 0) % parts
    except (TypeError, ValueError):
        idx = 0
    # A5：跨板块交错分批（旧实现 supported[lo:hi] 是连续区块 → 板块成块缺失）
    batches = _rotation_batches(supported, parts)
    idx = idx % len(batches)
    batch = batches[idx]
    stats["part"], stats["symbols"] = idx, len(batch)
    # A3：逐股票回补窗口。配置 data.qfq_backfill_days（默认 90）由 lead 写入 YAML；
    # 这里做防御式读取（未配置/非法 → 90），不依赖 schema 是否已加。
    if qfq_backfill_days is None:
        try:
            from aiq.config import load_config
            _raw_days = ((load_config().get("data") or {})
                         .get("qfq_backfill_days", 90))
            qfq_backfill_days = int(_raw_days)
        except Exception:  # noqa: BLE001
            qfq_backfill_days = 90
    try:
        qfq_backfill_days = max(1, int(qfq_backfill_days))
    except (TypeError, ValueError):
        qfq_backfill_days = 90
    _MAX_WINDOW_DAYS = 400
    _floor = (pd.Timestamp(today)
              - pd.Timedelta(days=_MAX_WINDOW_DAYS)).strftime("%Y-%m-%d")
    _anchors = _rotation_anchors(store, dv, batch, _floor)
    _windows: dict[str, tuple[str, int]] = {}
    for _s in batch:
        _lq, _fr = _anchors.get(str(_s), (None, None))
        _windows[str(_s)] = _rotation_window(
            today, _lq, _fr, lookback_days=lookback_days,
            qfq_backfill_days=int(qfq_backfill_days), max_days=_MAX_WINDOW_DAYS)
    _starts = [w[0] for w in _windows.values()] or [str(today)[:10]]
    _ends = [str(today)[:10]]
    start = min(_starts)                     # 最早窗口（写缓存失效起点用）
    stats.update({"window_min": min(_starts), "window_max": max(_starts),
                  "qfq_backfill_days": int(qfq_backfill_days)})
    try:
        st_symbols = {str(r["symbol"]) for r in store.query(
            "SELECT symbol FROM instrument WHERE is_st=1")}
    except Exception:  # noqa: BLE001
        st_symbols = set()

    for i, sym in enumerate(batch):
        try:
            _win_start = _windows.get(str(sym), (start, 0))[0]
            df = _bs_daily(sym, _win_start, today)
            if df is None or df.empty:
                stats["failed"] += 1
                continue
            _first = str(df["trade_date"].min())[:10]
            _row = store.query_one(
                "SELECT close FROM daily_bar WHERE symbol=? AND data_version=? "
                "AND trade_date<? ORDER BY trade_date DESC LIMIT 1", (sym, dv, _first))
            prev_close = {sym: (float(_row["close"]) if _row and _row["close"] else None)}
            rows = _normalize_bars(df, prev_close=prev_close, st_symbols=st_symbols)
            if rows is None or rows.empty:
                stats["failed"] += 1
                continue
            store.upsert_bars(rows.to_dict("records"), dv, source=source)
            stats["rows"] += len(rows)
        except Exception as e:  # noqa: BLE001
            stats["failed"] += 1
            if stats["failed"] <= 3:
                logger.warning("日线前复权轮转失败 %s: %s", sym, str(e)[:80])
        if delay_s:
            import time as _time
            _time.sleep(delay_s)
        if (i + 1) % 300 == 0:
            logger.info("日线前复权轮转进度 %d/%d（已写 %d 行）",
                        i + 1, len(batch), stats["rows"])

    store.execute("INSERT OR REPLACE INTO app_state(k, v) VALUES('bars_rotate_idx', ?)",
                  (str((idx + 1) % parts),))
    store.execute("INSERT OR REPLACE INTO app_state(k, v) VALUES('bars_rotate_at', ?)",
                  (f"{tz_now().isoformat()}|part={idx}|rows={stats['rows']}|src={source}",))
    # P0-2（2026-10-25 审查，已复核·证实）：轮转是**同一 data_version 下原地改写**
    # 最近 N 天 close，而特征缓存只按 symbol 最大日期增量 → 被改写日期的缓存特征
    # 永久停在旧价，训练（读缓存）与实盘（每次全量重算）对同一 (symbol,date) 给出
    # 不同值，且污染恰是时间衰减权重最高的最近行。这里记下窗口起点，供
    # compute_features_cached 判断该丢弃哪些缓存行。
    store.execute(
        "INSERT OR REPLACE INTO app_state(k, v) "
        "VALUES('bars_rotate_window_start', ?)", (str(start)[:10],))
    logger.info("日线前复权轮转完成：第 %d/%d 批 %d 只（跳过北交所 %d 只），写入 %d 行，"
                "失败 %d 只（窗口 %s~%s，source=%s；逐股票窗口 %s~%s，"
                "qfq_backfill_days=%d）",
                idx + 1, parts, len(batch), stats["skipped_unsupported"],
                stats["rows"], stats["failed"], start, today, source,
                stats.get("window_min"), stats.get("window_max"),
                int(qfq_backfill_days))
    return stats


def _current_data_version() -> str:
    """当前生效 data_version（延迟 import，避免 data 层反向依赖 ml 层的模块级耦合）。"""
    from aiq.ml import registry
    return registry.current_data_version()


def update_daily_bars(store: SqliteStore, provider: DataProvider,
                      symbols: list[str], data_version: str,
                      lookback_days: int = 1830, workers: int = 3,
                      rotate_qfq: bool = True) -> int:
    """增量补齐日线（线程池并发）+ 每日 1/5 市场的前复权收敛轮转。返回更新条数。

    P（2026-08-26 限流治理）：默认并发 8→3——实测 8 线程 + 四级降级放大
    触发新浪/腾讯全链路反爬（HTTP 456/501），配合 provider._http_throttle
    全局节流闸将有效请求速率压到站点风控阈值之下。

    P（2026-10-23 A 审计 P0-2）：增量缓存补完后追加
    `rotate_daily_bars_qfq()`（每天 1/5 市场、12 日窗口），把 `sina_raw`（不复权）
    逐段替换成 `baostock_qfq`（前复权）；失败不阻塞日更。
    """
    from aiq.common.timezone import now as tz_now
    from aiq.common.calendar import is_trade_date
    today = tz_now().strftime("%Y-%m-%d")
    # 用最近交易日作为"目标最新日"：周末/节假日不更新当日（audit HIGH bug：
    # 原用 wall-clock today，周末会把周五已是最新的股票误判为需更新）
    end = today if is_trade_date(today) else _prev_trade_date(today)
    default_start = (tz_now() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    # ST 标记（涨跌停 5%）：一次查询全量，传入归一化
    try:
        st_symbols = {str(r["symbol"]) for r in store.query(
            "SELECT symbol FROM instrument WHERE is_st=1")}
    except Exception:  # noqa: BLE001
        st_symbols = set()

    def _one(sym: str) -> int:
        try:
            rows = store.query(
                "SELECT MIN(trade_date) AS mn, MAX(trade_date) AS mx FROM daily_bar "
                "WHERE symbol=? AND data_version=?",
                (sym, data_version))
            mn = rows[0]["mn"] if rows and rows[0]["mn"] else ""
            mx = rows[0]["mx"] if rows and rows[0]["mx"] else ""
            if mx and mx >= end:
                return 0  # 已是最新
            # 已有完整历史 → 只增量拉缺的窗口；否则从 default_start 回填
            start = mx if (mn and mn <= default_start) else default_start
            df = provider.daily_hist(sym, start, end)
            if df is None or df.empty:
                return 0
            # P（2026-08-07 HuntDataExec）：真实 source 透传——provider 各降级
            # 分支在 df.attrs 标记；upsert 的"不同源不覆盖"防护据此生效
            # （sina_raw 不复权数据只补缺失窗口，不覆盖前复权行）
            source = str(df.attrs.get("source", "eastmoney")) if hasattr(df, "attrs") else "eastmoney"
            # P（2026-08-16）：窗口首根昨收从库内取（窗口内 shift 首根为 NaN，
            # upsert 会把库内正确的涨跌停价覆盖成 NULL）。取"窗口首日之前
            # 最后一个交易日"的 close——增量（start=mx）时即 mx 当日收盘；
            # 新股回填（窗口早于库内最早日期）时无更早行 → None → 首根保持 NaN
            _prev_close: dict[str, float | None] = {sym: None}
            _first_day = pd.Timestamp(df["trade_date"].min()).date().isoformat()
            _row = store.query_one(
                "SELECT close FROM daily_bar "
                "WHERE symbol=? AND data_version=? AND trade_date<? "
                "ORDER BY trade_date DESC LIMIT 1",
                (sym, data_version, _first_day))
            if _row and _row["close"] is not None:
                _prev_close[sym] = float(_row["close"])
            store.upsert_bars(
                _normalize_bars(df, prev_close=_prev_close, st_symbols=st_symbols)
                .to_dict("records"), data_version, source=source)
            return len(df)
        except Exception as e:  # noqa: BLE001
            logger.warning("日线更新失败 %s: %s", sym, e)
            return 0

    from concurrent.futures import ThreadPoolExecutor, as_completed
    total = 0
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_one, sym): sym for sym in symbols}
        for fut in as_completed(futures):
            total += fut.result()
            done += 1
            if done % 200 == 0:
                logger.info("日线更新进度 %d/%d", done, len(symbols))
    logger.info("日线更新完成: %d 只 / %d 条", len(symbols), total)
    # 1b) 前复权收敛轮转（P0-2）：每天 1/5 市场，把 sina_raw 逐段换成 baostock_qfq。
    # 放在增量之后：新日期的首行仍需由 provider 提供（baostock 当日可能滞后），
    # 随后由轮转在 ≤12 天内换成前复权；配合 upsert_bars 闸门，换过之后 raw 再也写不进去。
    if rotate_qfq:
        try:
            stats = rotate_daily_bars_qfq(store, end, data_version=data_version)
            logger.info("日线前复权轮转：%s", stats)
        except Exception as e:  # noqa: BLE001
            logger.warning("日线前复权轮转失败（不阻塞日更）: %s", e)
    return total


def update_fundamentals_sina(store: SqliteStore, symbols: list[str],
                             data_version: str, workers: int = 3) -> int:
    """新浪财务摘要（ak.stock_financial_abstract）→ fundamental 表。

    公告日 = 报告期末 + 保守滞后（年报 +4 个月，季报 +2 个月），确保不泄露未来
    数据（披露截止日分别为 4/30、4/30、8/31、10/31）。
    """
    import akshare as ak
    from aiq.common.timezone import now as tz_now
    import numpy as np

    valuation = _fetch_realtime_valuation()
    if valuation:
        covered = sum(1 for s in symbols if valuation.get(s))
        logger.info("实时估值快照: %d/%d 只可填充 pe/pb/市值", covered, len(symbols))

    def _num(v) -> float | None:
        if v is None or pd.isna(v):
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    def _one(sym: str) -> int:
        try:
            df = ak.stock_financial_abstract(symbol=sym)
            if df is None or df.empty or "指标" not in df.columns:
                return 0
            inds = df["指标"].astype(str)
            idx = {}
            for name, key in (("roe", "净资产收益率(ROE)"), ("revenue_yoy", "营业总收入增长率"),
                              ("net_profit_yoy", "归母净利润增长率"), ("eps", "基本每股收益")):
                m = inds[inds == key]
                if not m.empty:
                    idx[name] = m.index[0]
            if not idx:
                return 0
            period_cols = [c for c in df.columns if c != "指标" and str(c).isdigit()]
            rows = []
            for col in period_cols:
                period = pd.Timestamp(str(col))
                # 保守公告日：年报 +4 个月，其余 +2 个月
                lag = pd.DateOffset(months=4) if period.month == 12 else pd.DateOffset(months=2)
                announce = (period + lag).strftime("%Y-%m-%d")
                row = {"symbol": sym, "announce_date": announce,
                       "report_date": period.strftime("%Y-%m-%d"),
                       "roe": _num(df.loc[idx["roe"], col]) if "roe" in idx else None,
                       "net_profit_yoy": _num(df.loc[idx["net_profit_yoy"], col]) if "net_profit_yoy" in idx else None,
                       "revenue_yoy": _num(df.loc[idx["revenue_yoy"], col]) if "revenue_yoy" in idx else None,
                       "pe": None, "pb": None, "market_cap": None, "total_cap": None,
                       "turnover_rate": None, "dividend_yield": None, "data_version": data_version}
                rows.append(row)
            # P（2026-08-07 HuntDataExec 修复）：实时估值不再填"最新报告期"行——
            # 旧实现逐日 REPLACE 改写 announce_date=报告期+lag（过去日期）的行内容，
            # 历史 as-of 查询可见 8 月 7 日的估值 → 回测/回放未来函数泄漏。
            # 估值改为独立行：report_date=announce_date=写入日——历史 as-of（当天
            # 之前）不可见，实盘当日 as-of 可见；同日重复运行 REPLACE 幂等。
            val = valuation.get(sym)
            if val and (val.get("pe") is not None or val.get("pb") is not None
                        or val.get("market_cap") is not None):
                _today = tz_now().strftime("%Y-%m-%d")
                rows.append({"symbol": sym, "announce_date": _today,
                             "report_date": _today,
                             "roe": None, "net_profit_yoy": None,
                             "revenue_yoy": None,
                             "pe": val.get("pe"), "pb": val.get("pb"),
                             "market_cap": val.get("market_cap"),
                             "total_cap": val.get("total_cap"),
                             "turnover_rate": val.get("turnover_rate"),
                             "dividend_yield": None,
                             "data_version": data_version})
            if rows:
                store.executemany(
                    "INSERT OR REPLACE INTO fundamental(symbol, announce_date, report_date, pe, pb, "
                    "roe, net_profit_yoy, revenue_yoy, dividend_yield, market_cap, total_cap, "
                    "turnover_rate, data_version) VALUES(:symbol,:announce_date,:report_date,:pe,:pb,:roe,"
                    ":net_profit_yoy,:revenue_yoy,:dividend_yield,:market_cap,:total_cap,:turnover_rate,:data_version)",
                    rows)
                return len(rows)
        except Exception as e:  # noqa: BLE001
            logger.warning("新浪财务失败 %s: %s", sym, e)
        return 0

    from concurrent.futures import ThreadPoolExecutor, as_completed
    total, done = 0, 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_one, sym): sym for sym in symbols}
        for fut in as_completed(futures):
            total += fut.result()
            done += 1
            if done % 300 == 0:
                logger.info("财务更新进度 %d/%d", done, len(symbols))
    logger.info("新浪财务更新完成: %d 条", total)
    return total


def rotate_fund_flow_sina(store: SqliteStore, today: str, *, parts: int = 5,
                          lookback_days: int = 12, delay_s: float = 0.2,
                          symbols: list[str] | None = None,
                          session=None) -> dict:
    """资金流**口径收敛**：每天用新浪（主力净额 r0+r1）重写 1/parts 市场。

    为什么需要（A 审计 P1-3）：`main_net` 有两个不可互换的口径 ——
    新浪 `r0_net+r1_net`（主力净额，2021-07 起的历史）与同花顺 `净额`（总净额，
    2026-09-14 起的日更）。两者量级不同，混在一列会让 `f_main_net_ratio` 在切换日
    出现截面跳变。全市场新浪直连要 ~30 分钟（5,534 只 × 0.3s），塞不进 15:30 窗口，
    因此改为**按 symbol 轮转**：每天 1/parts（约 1,100 只、约 5.6 分钟），
    每次回补 `lookback_days` 个自然日 —— 于是 5 天后**过去 5 个交易日的所有股票**
    都已是新浪口径，之后每天新产生的那一行也必然被轮转覆盖到。

    游标存 `app_state['fund_flow_rotate_idx']`（跨进程、崩溃可续）。
    单只失败只记日志不中断（轮转下一轮会再来）。返回统计 dict。
    """
    from aiq.common.timezone import now as tz_now
    from aiq.data.sentiment_sources import (FUND_FLOW_COLUMNS, FUND_FLOW_UPSERT_SQL,
                                            fetch_fund_flow_sina)

    stats = {"parts": parts, "part": None, "symbols": 0, "rows": 0, "failed": 0}
    if symbols is None:
        symbols = [r["symbol"] for r in store.query(
            "SELECT symbol FROM instrument WHERE status='active' "
            "AND symbol != '000300' ORDER BY symbol")]
    if not symbols:
        return stats
    cur = store.query_one(
        "SELECT v FROM app_state WHERE k='fund_flow_rotate_idx'") or {}
    try:
        idx = int(cur.get("v") or 0) % parts
    except (TypeError, ValueError):
        idx = 0
    # A5（2026-10-27 t1 数据审计 P1-3）：跨板块交错分批——旧实现是排序后的
    # 连续区块，整块板块在同一天缺失/修正，口径收敛在板块维度不同步。
    batches = _rotation_batches(symbols, parts)
    idx = idx % len(batches)
    batch = batches[idx]
    stats["part"], stats["symbols"] = idx, len(batch)
    start = (pd.Timestamp(today) - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")

    rows: list[tuple] = []
    for i, sym in enumerate(batch):
        try:
            df = fetch_fund_flow_sina(sym, start, session=session)
            if df is not None and not df.empty:
                rows.extend(df[FUND_FLOW_COLUMNS].itertuples(index=False, name=None))
        except Exception as e:  # noqa: BLE001
            stats["failed"] += 1
            if stats["failed"] <= 3:
                logger.warning("轮转资金流失败 %s: %s", sym, str(e)[:80])
        if delay_s:
            import time as _time
            _time.sleep(delay_s)
        if (i + 1) % 300 == 0:
            logger.info("资金流轮转进度 %d/%d（已取 %d 行）", i + 1, len(batch), len(rows))

    if rows:
        store.executemany(FUND_FLOW_UPSERT_SQL, rows)
        stats["rows"] = len(rows)
    store.execute("INSERT OR REPLACE INTO app_state(k, v) VALUES('fund_flow_rotate_idx', ?)",
                  (str((idx + 1) % parts),))
    store.execute("INSERT OR REPLACE INTO app_state(k, v) VALUES('fund_flow_rotate_at', ?)",
                  (f"{tz_now().isoformat()}|part={idx}|rows={stats['rows']}",))
    logger.info("资金流轮转完成：第 %d/%d 批 %d 只，写入 %d 行，失败 %d 只（起点 %s）",
                idx + 1, parts, len(batch), stats["rows"], stats["failed"], start)
    return stats


def update_sentiment_data(store: SqliteStore, date: str | None = None) -> int:
    """盘后增量：资金流（同花顺即时 + 新浪轮转收敛）+ 涨停板池 + 近 5 日龙虎榜。

    资金流/涨停池只有"当日即时"快照（历史接口被东财封锁），每日收盘累计；
    龙虎榜支持区间查询，回补近 5 个自然日（含周末，防止停牌/节假漏数据）。
    date 缺省为今天；传历史日期时回填该日涨停池与龙虎榜（资金流仅即时，
    历史不可用，P1-10 回填脚本按日调用）。返回写入总条数。

    P（2026-10-23 A 审计 P1-3）：写入改为共用 `FUND_FLOW_UPSERT_SQL`（`source` 标注
    + `COALESCE` 保护 turnover/amount），并在此串上**新浪轮转**：同花顺先写全市场
    （拿到换手/成交额），随后新浪重写 1/5 市场的 main_net/超大单/大单（口径收敛）。
    顺序不能反 —— 反了新浪的主力净额会被同花顺的总净额覆盖。
    """
    from aiq.data.sentiment_sources import (FUND_FLOW_UPSERT_SQL, fetch_fund_flow,
                                            fetch_lhb, fetch_limit_up_pool)
    from aiq.common.timezone import now as tz_now

    today = date or tz_now().strftime("%Y-%m-%d")
    total = 0

    # 1) 资金流即时（仅当日增量抓取；历史回填时跳过）
    if date is None:
        try:
            ff = fetch_fund_flow()
            if not ff.empty:
                rows = [{"trade_date": today, **r} for r in ff.to_dict("records")]
                store.executemany(
                    "INSERT INTO fund_flow_daily(trade_date, symbol, main_net, "
                    "super_large_net, large_net, change_pct, turnover_rate, amount, source) "
                    "VALUES(:trade_date,:symbol,:main_net,:super_large_net,:large_net,"
                    ":change_pct,:turnover_rate,:amount,:source) "
                    "ON CONFLICT(trade_date, symbol) DO UPDATE SET "
                    "main_net=excluded.main_net, super_large_net=excluded.super_large_net, "
                    "large_net=excluded.large_net, "
                    "change_pct=COALESCE(excluded.change_pct, fund_flow_daily.change_pct), "
                    "turnover_rate=COALESCE(excluded.turnover_rate, fund_flow_daily.turnover_rate), "
                    "amount=COALESCE(excluded.amount, fund_flow_daily.amount), "
                    "source=excluded.source", rows)
                total += len(rows)
                logger.info("资金流即时更新 %d 条 (%s)", len(rows), today)
        except Exception as e:  # noqa: BLE001
            logger.warning("资金流更新失败: %s", e)
        # 1b) 新浪口径轮转（1/5 市场/天，5 天全库收敛）
        try:
            rotate_fund_flow_sina(store, today)
        except Exception as e:  # noqa: BLE001
            logger.warning("资金流口径轮转失败（不阻塞日更）: %s", e)


    # 2) 涨停板池
    try:
        zt = fetch_limit_up_pool(date=today.replace("-", ""))
        if not zt.empty:
            rows = [{"trade_date": today, **r} for r in zt.to_dict("records")]
            store.executemany(
                "INSERT OR REPLACE INTO limit_up_pool(trade_date, symbol, change_pct, "
                "latest_price, turnover_rate, first_limit_time, last_limit_time, "
                "open_times, limit_stat, flow_amt, is_zt) "
                "VALUES(:trade_date,:symbol,:change_pct,:latest_price,:turnover_rate,"
                ":first_limit_time,:last_limit_time,:open_times,:limit_stat,:flow_amt,:is_zt)",
                rows)
            total += len(rows)
            logger.info("涨停板池更新 %d 条 (%s)", len(rows), today)
    except Exception as e:  # noqa: BLE001
        logger.warning("涨停板池更新失败: %s", e)

    # 3) 龙虎榜（近 5 日回补，含周末；历史回填时以目标日为中心）
    try:
        from datetime import timedelta
        if date is None:
            start = (tz_now() - timedelta(days=7)).strftime("%Y%m%d")
            end = tz_now().strftime("%Y%m%d")
        else:
            start = (pd.Timestamp(date) - timedelta(days=3)).strftime("%Y%m%d")
            end = (pd.Timestamp(date) + timedelta(days=3)).strftime("%Y%m%d")
        lhb = fetch_lhb(start, end)
        if not lhb.empty:
            rows = lhb.to_dict("records")
            store.executemany(
                "INSERT OR REPLACE INTO lhb_record(trade_date, symbol, name, change_pct, "
                "close_price, net_buy, buy_amt, sell_amt) "
                "VALUES(:trade_date,:symbol,:name,:change_pct,:close_price,"
                ":net_buy,:buy_amt,:sell_amt)", rows)
            total += len(rows)
            logger.info("龙虎榜更新 %d 条 (%s ~ %s)", len(rows), start, end)
    except Exception as e:  # noqa: BLE001
        logger.warning("龙虎榜更新失败: %s", e)

    return total


def update_instruments(store: SqliteStore, snapshot: pd.DataFrame) -> int:
    """由快照维护 instrument 表（名称/板块/状态）。"""
    if snapshot is None or snapshot.empty:
        return 0
    rows = []
    for _, r in snapshot.iterrows():
        sym = str(r.get("symbol", "")).zfill(6)
        if not sym:
            continue
        name = str(r.get("name", ""))
        is_st = 1 if ("ST" in name or "退" in name) else 0
        rows.append((sym, name, sym[:3], None, None, is_st, "active"))
    if rows:
        # P（2026-08-04 审计 DL#4）：UPSERT 只更新可变字段——旧实现 INSERT OR
        # REPLACE 全行覆盖，list_date/delist_date 每次被清成 NULL（库内 5533 行
        # 全 NULL，上市日期信息永久丢失）。
        store.executemany(
            "INSERT INTO instrument(symbol, name, board, is_st, status) VALUES(?,?,?,?,?) "
            "ON CONFLICT(symbol) DO UPDATE SET name=excluded.name, board=excluded.board, "
            "is_st=excluded.is_st, status=excluded.status",
            [(r[0], r[1], r[2], r[5], r[6]) for r in rows])
    return len(rows)
