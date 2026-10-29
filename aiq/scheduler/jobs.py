"""APScheduler 作业编排。"""

from __future__ import annotations

import logging
from pathlib import Path

# 2026-10-28 事故兜底：PyInstaller 打包若漏了 dist-info，apscheduler 顶层会执行
#   release = importlib.metadata.version("APScheduler").split("-")[0]
# 而冻结环境下 version() 返回 None（不抛 PackageNotFoundError）→ AttributeError，
# 调度器直接起不来（生产 01:41 实测）。spec 已加 copy_metadata('APScheduler') 作为
# 正解；这里再加一层防御：仅在版本号返回 None/异常时兜底成 "3.5.0"，不改正常行为。
import importlib.metadata as _importlib_metadata

_orig_version = _importlib_metadata.version


def _version_or_default(name: str, default: str = "3.5.0") -> str:
    """冻结包里 version() 可能返回 None/抛异常；apscheduler 顶层不处理 None。"""
    try:
        v = _orig_version(name)
    except Exception:  # noqa: BLE001 - 任何异常都退回默认值，绝不让打包差异搞挂调度器
        return default
    return v if isinstance(v, str) and v else default


_importlib_metadata.version = _version_or_default  # type: ignore[assignment]

from apscheduler.executors.pool import ThreadPoolExecutor  # noqa: E402
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from aiq.common.timezone import now
from aiq.config import load_config
from aiq.data.incremental import (update_daily_bars, update_fundamentals_sina,
                                  update_instruments, update_sentiment_data)
from aiq.data.provider import DataProvider
from aiq.data.sqlite_store import SqliteStore
from aiq.notify.weixin_channel import WeixinChannel
from aiq.paper.account import PaperAccount
from aiq.pipeline.cycle import run_cycle
from aiq.pipeline.train import run_training

logger = logging.getLogger(__name__)


def _store(cfg: dict) -> SqliteStore:
    return SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])


def _parse_time(value: str, default: str) -> tuple[int, int]:
    """解析 "HH:MM" 为 (hour, minute)；非法输入回退 default。"""
    try:
        hh, mm = str(value).split(":")
        return int(hh), int(mm)
    except (ValueError, AttributeError):
        hh, mm = default.split(":")
        return int(hh), int(mm)


def _parse_retrain_time(value: str, default: str = "sun 20:00") -> tuple[str, int, int]:
    """解析 "weekday HH:MM"（如 "sun 20:00"）为 (weekday, hour, minute)。"""
    try:
        day, clock = str(value).split(" ", 1)
    except (ValueError, AttributeError):
        day, clock = default.split(" ", 1)
    hh, mm = _parse_time(clock, "20:00")
    return day, hh, mm


def close_summary() -> None:
    # P（2026-08-04 审计 Deploy）：非交易日跳过（节假日不推误导收盘总结）
    from aiq.common.calendar import is_trade_date
    from aiq.common.timezone import now as tz_now
    if not is_trade_date(tz_now().strftime("%Y-%m-%d")):
        return
    cfg = load_config()
    store = _store(cfg)
    # P（2026-10-22 板块双轨）：每个轨各推一条收盘总结（账户/持仓/权益都隔离）。
    # 旧实现只读 id=1 的单一账户——分轨后会把两轨的持仓算进同一个组合。
    from aiq.profiles import (LEGACY, has_column, profile_cfg, profile_names,
                              profile_spec)
    _names = profile_names(cfg)
    for _pf in _names:
        try:
            _c = profile_cfg(cfg, _pf) if _pf != LEGACY else cfg
            _close_summary_one(store, _c, _pf, profile_spec(cfg, _pf).get("label") or _pf)
        except Exception as e:  # noqa: BLE001
            logger.exception("收盘总结失败（轨 %s）: %s", _pf, e)


def _close_summary_one(store, cfg: dict, profile: str, label: str) -> None:
    """单轨收盘总结（原 close_summary 主体，按轨参数化）。"""
    from aiq.profiles import LEGACY, has_column, profile_names
    _pc = has_column(store, "paper_position")
    paper = PaperAccount(store, cfg, profile=profile)
    prices = {}
    snap = store.query("SELECT symbol, price FROM realtime_snapshot "
                       "WHERE ts=(SELECT MAX(ts) FROM realtime_snapshot)")
    for r in snap:
        prices[r["symbol"]] = r["price"]
    s = paper.mark_to_market(prices, now().isoformat())
    init = float(cfg["paper"]["initial_capital"])
    total = s.total_asset
    # 今日盈亏 = 今日权益 - 上一收盘权益（P2-8；无历史时按初始资金）
    if _pc and profile != LEGACY:
        prev = store.query_one(
            "SELECT total_asset FROM paper_equity WHERE profile=? AND ts<? "
            "ORDER BY ts DESC LIMIT 1", (profile, now().strftime("%Y-%m-%d")))
    else:
        prev = store.query_one(
            "SELECT total_asset FROM paper_equity WHERE ts<? ORDER BY ts DESC LIMIT 1",
            (now().strftime("%Y-%m-%d"),))
    day_pnl = total - (float(prev["total_asset"]) if prev else init)
    if _pc and profile != LEGACY:
        recs = store.query(
            "SELECT COUNT(*) AS n FROM recommendation WHERE profile=? AND ts>=?",
            (profile, now().strftime("%Y-%m-%d 00:00:00")))
    else:
        recs = store.query("SELECT COUNT(*) AS n FROM recommendation WHERE ts>=?",
                           (now().strftime("%Y-%m-%d 00:00:00"),))
    pos_lines = []
    for p in s.positions[:5]:
        pnl = (p["last_price"] - p["avg_cost"]) * p["qty"]
        pos_lines.append(f"{p['symbol']} {pnl:+,.0f}")
    _tag = f"【{label}】" if len(profile_names(cfg)) > 1 else ""
    title = f"AI量化收盘总结{_tag} {now().strftime('%Y-%m-%d')}"
    # P（2026-08-05 用户要求）：收盘总结推**详细持仓报告**（含建议/打分/止盈
    # 止损线）——原简版只有总资产/盈亏。
    try:
        from aiq.notify.report import build_holdings_report
        detail = build_holdings_report(store, cfg, profile=profile)
        text = (f"📊 AI量化收盘总结{_tag} {now().strftime('%Y-%m-%d')}\n"
                f"今日盈亏 {day_pnl:+,.0f} 元（累计 {(total / init - 1):+.2%}）\n"
                f"━━━━━━━━━━━━━━\n"
                + detail)
    except Exception as _e:  # noqa: BLE001
        logger.warning("详细收盘报告生成失败（回退简版）: %s", _e)
        text = (f"AI量化收盘总结{_tag} {now().strftime('%Y-%m-%d')}\n"
                f"总资产 {total:,.0f} 元（现金 {s.cash:,.0f} + 市值 {s.market_value:,.0f}）\n"
                f"今日盈亏 {day_pnl:+,.0f} 元（累计 {(total / init - 1):+.2%}）\n"
                f"今日推荐 {recs[0]['n'] if recs else 0} 条\n"
                + (f"持仓盈亏：{'；'.join(pos_lines)}\n" if pos_lines else "")
                + f"持仓 {len(s.positions)} 只")
    # P（2026-08-11 统一）：微信失败自动邮件兜底（push_with_fallback 复用 store）
    from aiq.notify.notifier import push_with_fallback
    push_with_fallback(store, title, text, cfg=cfg)


def daily_update() -> None:
    # P（2026-08-04 审计 Deploy）：互斥锁 + 交易日判断——旧实现无锁无判断：
    # 调度器重启/手动触发可并发双写；节假日（非交易日）也跑全量抓取并可能
    # 推误导收盘总结。
    from aiq.common.calendar import is_trade_date
    from aiq.common.timezone import now as tz_now
    from aiq.common.task_lock import acquire_task_lock
    _today = tz_now().strftime("%Y-%m-%d")
    if not is_trade_date(_today):
        logger.info("非交易日 %s，跳过 daily_update", _today)
        return
    from aiq.common.task_lock import acquire_task_lock, release_task_lock
    _cfg = load_config()
    if not acquire_task_lock(_cfg["paths"]["data_dir"], "daily_update"):
        logger.warning("已有 daily_update 在运行（锁占用），跳过本次")
        return
    try:
        _daily_update_impl()
    finally:
        release_task_lock(_cfg["paths"]["data_dir"], "daily_update")


def _daily_update_impl() -> None:
    cfg = load_config()
    store = _store(cfg)
    # P（2026-09-16 修复 NameError）：_today 原先只在 daily_update() 里定义，
    # 本函数内多处使用（如商品期货增量）→ 运行到即 NameError，沪铜特征
    # （f_cu_mom_20/60）自 8/25 起静默停更。在此按同一时区口径重新取。
    from aiq.common.timezone import now as _tz_now
    _today = _tz_now().strftime("%Y-%m-%d")
    provider = DataProvider()
    symbols = [r["symbol"] for r in store.query("SELECT symbol FROM instrument WHERE status='active'")]
    # P：指数日线必须随增量更新（000300 不在 instrument 表——个股比指数多 1 天时
    # f_rel_ret_* 缺失 → 模型推理特征名不匹配 → ML 降级 0 信号，部署验收发现）
    symbols = list(dict.fromkeys([*symbols, "000300",
                                  str(cfg["backtest"].get("benchmark", "000300"))]))
    if not symbols:
        try:
            symbols = provider.all_symbols()
        except Exception as e:  # noqa: BLE001
            logger.warning("代码表失败: %s", e)
    if not symbols:
        return
    from aiq.ml import registry
    dv = registry.current_data_version()
    n_bars = update_daily_bars(store, provider, symbols, dv)
    # 2026-10-29（数据治理）：amount 覆盖率守门 + 自动回填。
    # 背景：sina_raw 日更不带 amount → 最近 1~2 天 amount 大面积为 NULL，
    # f_amt_z20/f_amt_z60/f_amihud_5 整列 NaN 被训练均值填充（实盘实测 ERROR）。
    # 这里只补最近 3 天、只 UPDATE NULL 行；失败不阻塞主流程。
    try:
        from aiq.data.amount_guard import ensure_amount_coverage
        _cov = ensure_amount_coverage(store, dv, days=3)
        logger.info("amount 覆盖率守门：%s",
                    {k: "%.0f%%" % (100 * v["ratio"]) for k, v in _cov.items()})
    except Exception as e:  # noqa: BLE001
        logger.warning("amount 覆盖率守门失败（不阻塞）: %s", e)
    n_fund = update_fundamentals_sina(store, symbols, dv)
    n_sent = update_sentiment_data(store)
    # M3（2026-08-16）：估值增量（快照口径 pb/换手/流通市值）+ pe_ttm 新鲜度
    # 自检——此前 daily_valuation 只能手动跑 fetch_valuation 回补，忘了跑则
    # 估值特征静默失效（推理分布漂移无告警）
    n_val = 0
    try:
        from aiq.data.incremental import (check_valuation_freshness,
                                          update_valuation_snapshot)
        n_val = update_valuation_snapshot(store, dv)
        fresh, msg = check_valuation_freshness(store, dv)
        if not fresh:
            logger.error("估值数据新鲜度告警：%s", msg)
            store.execute(
                "INSERT OR REPLACE INTO app_state(k, v) VALUES('valuation_stale', ?)",
                (msg,))
        else:
            store.execute("DELETE FROM app_state WHERE k='valuation_stale'")
    except Exception as e:  # noqa: BLE001
        logger.warning("估值增量更新失败（不阻塞）: %s", e)
    # P（2026-08-24 商品期货增量）：沪铜主力日线（f_cu_mom_20/60 特征源；
    # IC 验证月度 Spearman +0.242）。容错不阻塞；期货接口与股票数据源独立。
    try:
        import pandas as _pd
        import akshare as _ak
        _cu = _ak.futures_main_sina(
            symbol="CU0",
            start_date=(_pd.Timestamp(_today) - _pd.Timedelta(days=40))
            .strftime("%Y%m%d"),
            end_date=_today.replace("-", ""))
        _dcol = next(x for x in _cu.columns if "日期" in x)
        _ccol = next(x for x in _cu.columns if "收盘" in x)
        _acol = next((x for x in _cu.columns if "成交量" in x), None)
        _rows = [(str(d)[:10], "CU", float(cl),
                  float(v) if _acol and v == v else None)
                 for d, cl, v in zip(_cu[_dcol], _cu[_ccol],
                                     _cu[_acol] if _acol else [None] * len(_cu))]
        store.executemany("INSERT OR REPLACE INTO commodity_daily "
                          "VALUES(?,?,?,?)", _rows)
        logger.info("沪铜增量 %d 行", len(_rows))
    except Exception as e:  # noqa: BLE001
        logger.warning("沪铜增量更新失败（不阻塞）: %s", e)
    # P2-4.6 事件数据（业绩预告/解禁/减持；容错，网络受限时自动跳过）
    try:
        from aiq.data.events import update_events
        n_ev = update_events(store, symbols[:200])  # 全市场太慢，先覆盖活跃池
    except Exception as e:  # noqa: BLE001
        logger.warning("事件数据更新失败（不阻塞）: %s", e)
    # P2-4.8 快照保留：明细按日聚合归档后删除（控制 DB 膨胀）
    from aiq.data.incremental import prune_snapshots
    n_pruned = prune_snapshots(store, int(cfg["schedule"].get("snapshot_retention_days", 5)))
    # P（2026-08-16 滞后告警）：代理故障会使部分股票日线连续漏更（8-13/8-14
    # 实证 61 只滞后两天 → 特征切片丢弃 → 邮件"无模型分"）。更新结束显式统计，
    # 当天暴露而不是数天后倒查。
    try:
        _mx = store.query_one("SELECT MAX(trade_date) AS m FROM daily_bar")["m"]
        _lag = store.query_one(
            "SELECT COUNT(*) AS n FROM (SELECT symbol FROM daily_bar WHERE data_version=? "
            "GROUP BY symbol HAVING MAX(trade_date)<?)", (dv, _mx))["n"]
        if int(_lag or 0) > 20:
            logger.error("日线滞后告警：%d 只股票未更新到 %s（数据源/代理故障），"
                         "次日自动重试；持续滞后会丢失模型分", int(_lag), _mx)
            store.execute(
                "INSERT OR REPLACE INTO app_state(k, v) VALUES('bars_lagging', ?)",
                (f"{_lag} 只 <{_mx}",))
        else:
            store.execute("DELETE FROM app_state WHERE k='bars_lagging'")
    except Exception as e:  # noqa: BLE001
        logger.warning("滞后统计失败（不阻塞）: %s", e)
    logger.info("日线更新 %d 条，财务更新 %d 条，情绪数据 %d 条，估值增量 %d 行，快照清理 %d 行",
                n_bars, n_fund, n_sent, n_val, n_pruned)


def retrain_check() -> None:
    cfg = load_config()
    store = _store(cfg)
    from aiq.pipeline.auto import should_retrain
    from aiq.profiles import profile_names, profile_spec
    try:
        need, reason = should_retrain(store, cfg)
        if not need:
            logger.info("自训练检查：%s", reason)
            return
        logger.info("自训练触发：%s", reason)
        # P（2026-10-22 板块双轨）：逐轨重训。每轨只用自己的 boards 训练，
        # 特征在并集上只建一次（train.py 内部实现），第二轨命中缓存。
        # P1-8（2026-10-25 审查，已复核·证实）：**必须子进程**。
        # 旧实现把两轨完整训练留在调度器进程内跑（情绪全表 +5GB、特征帧 ~2.5GB），
        # 而 Guard2 对 scheduler 进程 RSS>2560MB 强杀 → "重训一触发，调度器被杀、
        # 训练报废、后续周期全丢"。cycle/fetch 早已子进程化，唯独这里漏了。
        from aiq.scheduler.simple import _spawn_cli_subprocess

        _names = profile_names(cfg)
        # 2026-10-26 复核（第一性原理评估第 5 条）：**训练入口必须一致**。
        # 旧实现用 profiles.<track>.boards（= **交易池**）当训练范围，而实验入口
        # （server_grid.py）已按 ml.train_boards 解耦：非空按它训练、为空则全 A 股。
        # 用户把交易池收窄到纯主板后，自动重训会被静默收窄成"主板-only"——
        # 同一个 model_version 前面可能因启动方式不同而训练总体不同。
        # 现统一：训练板块只看 ml.train_boards；为空 = 全 A 股（不传 --boards）。
        _train_boards = [str(b) for b in
                         ((cfg.get("ml") or {}).get("train_boards") or [])]
        for _pf in _names:
            _argv = ["train", "--profile", _pf]
            if _train_boards:
                _argv += ["--boards", ",".join(_train_boards)]
            try:
                _spawn_cli_subprocess(*_argv)
                logger.info("自训练已提交子进程（轨 %s，训练板块=%s）——"
                            "内存与调度器隔离，进度见 train_progress.json",
                            _pf, ",".join(_train_boards) or "全 A 股")
            except Exception as _e:  # noqa: BLE001
                logger.exception("自训练子进程启动失败（轨 %s）: %s", _pf, _e)
    except Exception as e:  # noqa: BLE001
        logger.exception("自训练失败: %s", e)


def valuation_backfill() -> None:
    """pe_ttm/ps_ttm 周期回补（周日 22:30，spec 唯一来源=specs.py）。"""
    from aiq.common.task_lock import acquire_task_lock, release_task_lock
    _cfg = load_config()
    if not acquire_task_lock(_cfg["paths"]["data_dir"], "valuation_backfill"):
        logger.warning("已有 valuation_backfill 在运行，跳过本次")
        return
    try:
        store = _store(_cfg)
        from aiq.ml import registry
        from aiq.data.valuation import backfill_recent
        backfill_recent(store, registry.current_data_version())
    except Exception as e:  # noqa: BLE001
        logger.exception("估值回补失败: %s", e)
    finally:
        release_task_lock(_cfg["paths"]["data_dir"], "valuation_backfill")


def build_scheduler(cfg: dict | None = None) -> BackgroundScheduler:
    """APScheduler 版作业表（dev 用；spec 唯一来源 = scheduler/specs.py，
    与 exe 的 SimpleScheduler 共享同一清单，P）。"""
    cfg = cfg or load_config()
    from aiq.scheduler.specs import build_job_specs
    job_defaults = {"coalesce": True, "max_instances": 1, "misfire_grace_time": 300}
    sched = BackgroundScheduler(
        timezone=cfg["schedule"]["timezone"],
        job_defaults=job_defaults,
        executors={"default": ThreadPoolExecutor(4),
                   "train": ThreadPoolExecutor(1)})   # 训练/回测独占单 worker（P3-4）
    for sp in build_job_specs(cfg):
        if sp.job_id.startswith("intraday_"):
            hh, mm = sp.spec.split(":")
            sched.add_job(run_cycle, CronTrigger(day_of_week="mon-fri",
                                                  hour=int(hh), minute=int(mm)),
                          id=sp.job_id, args=[None, False])
        elif sp.job_id == "close_summary":
            hh, mm = _parse_time(sp.spec, "15:05")
            sched.add_job(close_summary, CronTrigger(day_of_week="mon-fri",
                                                     hour=hh, minute=mm),
                          id=sp.job_id)
        elif sp.job_id == "daily_update":
            hh, mm = _parse_time(sp.spec, "15:30")
            sched.add_job(daily_update, CronTrigger(day_of_week="mon-fri",
                                                    hour=hh, minute=mm),
                          id=sp.job_id)
        elif sp.job_id == "retrain_check":
            day, hh, mm = _parse_retrain_time(sp.spec)
            sched.add_job(retrain_check, CronTrigger(day_of_week=day,
                                                     hour=hh, minute=mm),
                          id=sp.job_id, executor="train")
        elif sp.job_id == "valuation_backfill":
            day, hh, mm = _parse_retrain_time(sp.spec, "sun 22:30")
            sched.add_job(valuation_backfill, CronTrigger(day_of_week=day,
                                                          hour=hh, minute=mm),
                          id=sp.job_id, executor="train")
    return sched
