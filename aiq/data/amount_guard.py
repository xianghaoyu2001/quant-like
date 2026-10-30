# -*- coding: utf-8 -*-
"""amount 覆盖率守门与自动回填（2026-10-29 数据治理）。

背景：sina_raw 日更不携带 amount（2026-10-27 有 81% NULL、10-28 100% NULL），
而 baostock_qfq 轮转每天只重刷 1/5 市场、需数日才补齐 → 最近 1~2 天
daily_bar.amount 大面积为空 → 特征 f_amt_z20/f_amt_z60/f_amihud_5 整列
NaN，被训练均值填充（实盘周期实测 ERROR 日志）。

做法：
1. check_amount_coverage：逐日统计 amount 非空率（只看 data_version，
   避免 v1/v2 双版本重复计数）；
2. ensure_amount_coverage：最近 N 个交易日非空率 < 阈值（默认 90%）→
   写 app_state 告警 + 用 baostock 逐只回填该日 NULL amount（只 UPDATE
   NULL 行，不改任何已有值、不改价格）→ 复核，恢复后清告警。

纪律：
- 只补最近 N 天（默认 3），历史不回填（v1 amount 的 5-6% 长期背景缺口是
  训练分布本身的口径，不动它）；
- 绝不 fillna(0)：0 表示成交额恰为 0，与无数据语义不同；
- 回填是数据修复，不改变特征代码/缓存键（数据指纹会变 → 训练缓存自动失效，
  属预期行为）。
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

MIN_RATIO = 0.90
LOOKBACK_DAYS = 3


def check_amount_coverage(store, dv: str, days: int = LOOKBACK_DAYS) -> dict:
    """返回 {trade_date: {n, nulls, ratio, ok}}（按日期倒序，只看最近 days 个交易日）。"""
    rows = store.query(
        "SELECT trade_date, COUNT(*) AS n, "
        "       SUM(CASE WHEN amount IS NULL THEN 1 ELSE 0 END) AS nulls "
        "FROM daily_bar WHERE data_version = ? "
        "GROUP BY trade_date ORDER BY trade_date DESC LIMIT ?", (dv, int(days)))
    out = {}
    for r in rows or []:
        n = int(r["n"] or 0)
        nulls = int(r["nulls"] or 0)
        ratio = (n - nulls) / n if n else 0.0
        out[str(r["trade_date"])[:10]] = {
            "n": n, "nulls": nulls, "ratio": round(ratio, 4),
            "ok": bool(n > 0 and ratio >= MIN_RATIO)}
    return out


def _missing_symbols(store, dv: str, date: str) -> list[str]:
    rows = store.query(
        "SELECT symbol FROM daily_bar WHERE data_version = ? AND trade_date = ? "
        "AND amount IS NULL", (dv, date))
    return [str(r["symbol"]).zfill(6) for r in rows or []]


def purge_live_feature_cache() -> int:
    """删除实盘日频特征缓存（data/cache/live_features_*.pkl）。

    2026-10-29 事故：实盘缓存键的源表指纹只含 COUNT(*) + MAX(date)，
    amount 回填只改内容不改行数/日期 → 指纹不变 → 周期命中陈旧缓存，
    f_amt_z20/f_amt_z60 整列 NaN 被训练均值填充。修管线指纹需改
    features/pipeline.py（会使训练特征缓存失效，今晚训练期间不能动）→ 先在
    数据维修路径里主动清缓存（重建一次约 1 分钟/周期，代价可接受）。
    """
    from pathlib import Path as _Path
    from aiq.config import load_config
    try:
        cfg = load_config()
        cdir = _Path(str((cfg.get("paths") or {}).get("data_dir") or ".")) / "cache"
    except Exception:  # noqa: BLE001
        return 0
    n = 0
    for f in sorted(cdir.glob('live_features_*.pkl')):
        try:
            f.unlink()
            n += 1
        except OSError:
            pass
    if n:
        logger.warning('已清除 %d 个实盘特征缓存（amount 回填后指纹未变，必须强制重建）', n)
    return n


def backfill_amount(store, dv: str, dates: list[str]) -> int:
    """用 baostock 逐只回填指定日期仍为 NULL 的 amount；返回更新行数。"""
    from aiq.data import baostock_client as bsc

    total = 0
    for date in dates:
        syms = _missing_symbols(store, dv, date)
        if not syms:
            continue
        logger.info("amount 回填 %s：缺失 %d 只", date, len(syms))
        updates = []
        for i, sym in enumerate(syms):
            try:
                df = bsc.fetch_daily(sym, date, date)
                if df is None or df.empty or "amount" not in df.columns:
                    continue
                v = df["amount"].iloc[-1]
                if v is not None and float(v) > 0:
                    updates.append((float(v), sym, date))
            except Exception:  # noqa: BLE001
                continue
            if (i + 1) % 1000 == 0:
                logger.info("amount 回填 %s 进度 %d/%d", date, i + 1, len(syms))
        if updates:
            store.executemany(
                "UPDATE daily_bar SET amount = ? WHERE symbol = ? AND trade_date = ? "
                "AND data_version = ? AND amount IS NULL",
                [(*u, dv) for u in updates])
            total += len(updates)
        logger.info("amount 回填 %s：更新 %d 行，剩余 NULL %d",
                    date, len(updates), len(_missing_symbols(store, dv, date)))
    return total


def backfill_from_spot(store, dv: str, date: str) -> int:
    """用新浪全市场快照补 **当日** amount（收盘后快照含全天成交额）。

    为什么需要：baostock 当日数据要等到晚间才更新（2026-10-29 实测 16:00 时
    query 10-29 返回空），而 15:30 日更当日就需要 amount 供次日特征。
    仅当 date == 今天（Asia/Shanghai）时调用；快照字段：代码/成交额。
    """
    rows = _missing_symbols(store, dv, date)
    if not rows:
        return 0
    try:
        from aiq.common.timezone import now as _tz_now
    except Exception:  # noqa: BLE001
        return 0
    if _tz_now().strftime('%Y-%m-%d') != date:
        logger.info('amount 快照兜底跳过：%s 不是今天', date)
        return 0
    amt = {}
    # 2026-10-30 修复：优先 provider 快照（新浪/腾讯兜底，实测可用）；
    # akshare 东财入口在本网络被墙，仅作最后兜底。
    try:
        from aiq.data.provider import DataProvider
        _df = DataProvider().spot_snapshot()
        if _df is not None and not _df.empty and 'amount' in _df.columns:
            for _sym, _a in zip(_df['symbol'].astype(str), _df['amount']):
                try:
                    _v = float(_a)
                except Exception:  # noqa: BLE001
                    continue
                if _v > 0:
                    amt[_sym.zfill(6)] = _v
    except Exception as e:  # noqa: BLE001
        logger.warning('amount 快照兜底（provider）失败: %s', e)
    if not amt:
        try:
            import akshare as ak
            df = ak.stock_zh_a_spot()
            for code, v in zip(df['代码'].astype(str), df['成交额']):
                sym = code[2:] if code[:2] in ('sh', 'sz', 'bj') else code
                try:
                    a = float(v)
                except Exception:  # noqa: BLE001
                    continue
                if a > 0:
                    amt[sym.zfill(6)] = a
        except Exception as e:  # noqa: BLE001
            logger.warning('amount 快照兜底（akshare）失败: %s', e)
    if not amt:
        return 0
    updates = [(amt[s], s) for s in rows if s in amt]
    if updates:
        store.executemany(
            'UPDATE daily_bar SET amount = ? WHERE symbol = ? AND trade_date = ? '
            "AND data_version = ? AND amount IS NULL",
            [(a, s, date, dv) for a, s in updates])
    logger.info('amount 快照兜底 %s：补 %d / %d 只', date, len(updates), len(rows))
    return len(updates)


def ensure_amount_coverage(store, dv: str, days: int = LOOKBACK_DAYS,
                           backfill: bool = True) -> dict:
    """检查最近 amount 覆盖率；不足则告警 + 回填。返回（回填后）覆盖率字典。"""
    cov = check_amount_coverage(store, dv, days)
    bad = [d for d, v in cov.items() if not v["ok"]]
    if not bad:
        try:
            store.execute("DELETE FROM app_state WHERE k = 'amount_stale'")
        except Exception:  # noqa: BLE001
            pass
        return cov
    msg = "; ".join("%s=%.0f%%" % (d, 100 * cov[d]["ratio"]) for d in bad)
    logger.error("amount 覆盖率不足（阈值 %.0f%%）：%s —— 触发 baostock 回填",
                 MIN_RATIO * 100, msg)
    try:
        store.execute("INSERT OR REPLACE INTO app_state(k, v) "
                      "VALUES('amount_stale', ?)", (msg,))
    except Exception:  # noqa: BLE001
        pass
    if not backfill:
        purge_live_feature_cache()
        return cov
    # amount 内容变化不会改变实盘缓存指纹 → 先清缓存，避免下个周期命中陈旧特征
    purge_live_feature_cache()
    # 2026-10-30 修复顺序：**当日**先走快照兜底（秒级）；其它缺失日再走
    # baostock 逐只回填（慢，且当日 15:30 时 baostock 通常尚无数据）。
    from aiq.common.timezone import now as _tz_now0
    _today0 = _tz_now0().strftime('%Y-%m-%d')
    _slow = [d for d in sorted(bad) if d != _today0]
    if _today0 in bad:
        try:
            backfill_from_spot(store, dv, _today0)
        except Exception as e:  # noqa: BLE001
            logger.warning("amount 当日快照兜底失败: %s", e)
    if _slow:
        try:
            n = backfill_amount(store, dv, _slow)
            logger.info("amount 回填完成：更新 %d 行", n)
        except Exception as e:  # noqa: BLE001
            logger.warning("amount 回填失败（不阻塞主流程）: %s", e)
    else:
        logger.info("amount 回填：当日已用快照兜底，无需 baostock 逐只回填")
    cov2 = check_amount_coverage(store, dv, days)
    # 2026-10-29：baostock 当日数据要等晚间；若当日仍缺，用新浪快照兜底。
    still_bad = [d for d, v in cov2.items() if not v["ok"]]
    if still_bad:
        from aiq.common.timezone import now as _tz_now
        _today = _tz_now().strftime("%Y-%m-%d")
        for _d in still_bad:
            if _d == _today:
                try:
                    backfill_from_spot(store, dv, _d)
                except Exception as e:  # noqa: BLE001
                    logger.warning("amount 快照兜底失败: %s", e)
        cov2 = check_amount_coverage(store, dv, days)
    if all(v["ok"] for v in cov2.values()):
        try:
            store.execute("DELETE FROM app_state WHERE k = 'amount_stale'")
        except Exception:  # noqa: BLE001
            pass
    return cov2
